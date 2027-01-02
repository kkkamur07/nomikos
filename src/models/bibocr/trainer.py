"""Hugging Face Trainer integration for the PyTorch CTC Bibocr recognizer."""

#! need to change the zero weight and bias
from __future__ import annotations

import copy
import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, TrainOutput

from ...augmentation.augmentation import DEFAULT_COPIES
from ...early_stopping import EarlyStoppingCallback
from ...metrics.languages import language_indices
from ...metrics.metrics import (
    compute_reference_length_counts,
    compute_sequence_length_metrics,
    compute_text_metrics,
)
from .arch import DEFAULT_ARCH as _DEFAULT_ARCH
from .arch import MODELS as _ARCH_MODELS
from .checkpoint import load_bibocr_checkpoint, save_bibocr_checkpoint
from .codec import CharacterCodec
from .config import default_model_config
from .ctc_steps import ctc_step_report, write_ctc_step_report
from .cuda_graph import BibocrCUDAGraphRunner
from .data import (
    BibocrAugmentedDataset,
    BibocrLineDataset,
    LengthBucketBatchSampler,
    bibocr_worker_init_fn,
    collate_ctc,
    collect_samples,
    repeat_syriac_2024_train,
)
from .model import BibocrTorchModel
from .textorder import TEXT_ORDER_KEY, TextOrder, require_text_order

LOGGER = logging.getLogger(__name__)

# Rebound by src.models.bibocr.arch.apply(); slim is the default encoder width.
MODEL_CLASS: type[BibocrTorchModel] = _ARCH_MODELS[_DEFAULT_ARCH]


TRAIN_OCR_METRIC_NAMES = (
    "cer",
    "wer",
    "exact_match",
    "sroie_precision",
    "sroie_recall",
    "sroie_f1",
)
EVAL_OCR_METRIC_NAMES = TRAIN_OCR_METRIC_NAMES
_EMA_FILENAME = "bibocr_ema.pt"
_METADATA_FILENAME = "bibocr_metadata.json"


@dataclass(frozen=True)
class BibocrTrainingSettings:
    epochs: int
    batch_size: int
    workers: int
    learning_rate: float
    weight_decay: float
    line_height: int
    device: str
    temperature: float
    lstm_layers: int
    dropout_rate: float = 0.3
    center_normalization: bool = True
    conv0_filters: int = 40
    conv1_filters: int = 60
    checkpoint: Path | None = None
    mode: str = "train"
    train_split: str = "train"
    validation_split: str = "val"
    copies: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_COPIES))
    augmentation_probability: float = 1.0
    # None = per-tier defaults (easy 3 / mild 2 / hard 1 / random 1); an int
    # forces that many ops on every augmented copy (aug study uses 1).
    operations_per_copy: int | None = None
    ema_decay: float = 0.99
    logging_steps: int = 10
    warmup_ratio: float = 0.09
    checkpoint_top_k: int = 1
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0
    seed: int = 1111
    # Order of the CTC targets; "display" is the left-to-right reading of the image.
    text_order: TextOrder = "display"
    # Opt-in runtime speedups (all off by default for zero behavior change).
    amp_bf16: bool = False
    torch_compile: bool = False
    cache_images_in_ram: bool = False
    # Bucketed CUDA graphs for lossless Ampere+ training acceleration.
    cuda_graphs: bool = True
    # Opt-in length-bucketed batching (strictly OFF by default to preserve exact batch composition).
    length_bucket_batching: bool = False


class _ChainedWorkerInit:
    """Picklable DataLoader worker_init_fn capping OpenCV/PyTorch threads."""

    def __init__(self, inner: Callable[[int], None] | None) -> None:
        self.inner = inner

    def __call__(self, worker_id: int) -> None:
        bibocr_worker_init_fn(worker_id)
        if self.inner is not None:
            self.inner(worker_id)


def _unwrap_bibocr_model(model: nn.Module) -> BibocrTorchModel:
    """Return the underlying BibocrTorchModel even if wrapped by torch.compile."""
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    if not isinstance(model, BibocrTorchModel):
        raise TypeError("BibocrTrainer requires a BibocrTorchModel.")
    return model


class ExponentialMovingAverage:
    """Maintain an evaluation-ready exponential moving average of model weights."""

    def __init__(self, model: BibocrTorchModel, decay: float) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError(
                "Bibocr ema_decay must be greater than or equal to zero and less than one."
            )
        self.decay = decay
        self.model = copy.deepcopy(model).requires_grad_(False)
        self.model.eval()
        self._cached_source_id: int | None = None
        self._cached_device: torch.device | None = None
        self._float_targets: list[Tensor] = []
        self._float_sources: list[Tensor] = []
        self._nonfloat_pairs: list[tuple[Tensor, Tensor]] = []

    def _rebuild_cache(self, raw_model: BibocrTorchModel, device: torch.device) -> None:
        source = raw_model.state_dict()
        target = self.model.state_dict()
        float_targets: list[Tensor] = []
        float_sources: list[Tensor] = []
        nonfloat_pairs: list[tuple[Tensor, Tensor]] = []
        for name, target_value in target.items():
            source_value = source[name].detach()
            if torch.is_floating_point(target_value):
                float_targets.append(target_value)
                float_sources.append(source_value)
            else:
                nonfloat_pairs.append((target_value, source_value))
        self._float_targets = float_targets
        self._float_sources = float_sources
        self._nonfloat_pairs = nonfloat_pairs
        self._cached_source_id = id(raw_model)
        self._cached_device = device

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        raw_model = _unwrap_bibocr_model(model)
        target_device = next(self.model.parameters()).device
        if (
            self._cached_source_id != id(raw_model)
            or self._cached_device != target_device
        ):
            self._rebuild_cache(raw_model, target_device)
        if self._float_targets:
            torch._foreach_lerp_(self._float_targets, self._float_sources, 1.0 - self.decay)
        for target_value, source_value in self._nonfloat_pairs:
            target_value.copy_(source_value)


class _EMACallback(TrainerCallback):
    """Update Bibocr's EMA after each completed optimizer step."""

    def __init__(self, ema: ExponentialMovingAverage) -> None:
        self.ema = ema
        self._device: torch.device | None = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is not None:
            self._device = next(model.parameters()).device
            if next(self.ema.model.parameters()).device != self._device:
                self.ema.model.to(self._device)
        return control

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is not None:
            if self._device is None:
                self._device = next(model.parameters()).device
                if next(self.ema.model.parameters()).device != self._device:
                    self.ema.model.to(self._device)
            self.ema.update(model)
        return control


class _ReportCallback(TrainerCallback):
    """Forward normalized Trainer logs to the CLI's JSONL and W&B reporter."""

    def __init__(self, report: Callable[[dict[str, float]], None] | None) -> None:
        self.report = report

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.report is None or not state.is_world_process_zero or not logs:
            return control
        metrics = {
            key: float(value)
            for key, value in logs.items()
            if isinstance(value, int | float) and not isinstance(value, bool)
        }
        metrics["step"] = float(state.global_step)
        if state.epoch is not None:
            metrics.setdefault("epoch", float(state.epoch))
        self.report(metrics)
        return control


class _TrainerCompatibleConfig:
    """Expose Bibocr's immutable config through Trainer's mutable interface."""

    def __init__(self, bibocr_config: object) -> None:
        self._bibocr_config = bibocr_config
        self.use_cache = False

    def __getattr__(self, name: str) -> object:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._bibocr_config, name)


class BibocrTrainer(Trainer):
    """Adapt Hugging Face Trainer's lifecycle to Bibocr's CTC contract."""

    def __init__(
        self,
        *args: Any,
        codec: CharacterCodec,
        ema: ExponentialMovingAverage,
        line_height: int,
        temperature: float,
        language_eval_datasets: dict[str, Dataset[dict[str, object]]],
        amp_bf16: bool = False,
        torch_compile: bool = False,
        cuda_graphs: bool = False,
        length_bucket_batching: bool = False,
        **kwargs: Any,
    ) -> None:
        model = kwargs.get("model")
        if not isinstance(model, nn.Module):
            raise TypeError("BibocrTrainer requires a BibocrTorchModel.")
        raw_model = _unwrap_bibocr_model(model)
        self.lstm_layers = sum(layer.kind == "bilstm" for layer in raw_model.config.layers)
        raw_model.config = _TrainerCompatibleConfig(raw_model.config)
        super().__init__(*args, **kwargs)
        self.codec = codec
        self.ema = ema
        self.line_height = line_height
        self.temperature = temperature
        self.language_eval_datasets = language_eval_datasets
        self.amp_bf16 = amp_bf16
        self.torch_compile = torch_compile
        self.cuda_graphs = cuda_graphs and not torch_compile
        self.length_bucket_batching = length_bucket_batching
        self._cuda_graph_runner: BibocrCUDAGraphRunner | None = None
        if torch_compile:
            _unwrap_bibocr_model(self.model).compile_encoder()
        self.loss_function = nn.CTCLoss(blank=0, zero_infinity=True)
        self.latest_train_text_metrics: dict[str, float] | None = None
        self.latest_train_loss: float | None = None
        self.latest_learning_rate: float | None = None

    def get_train_dataloader(self) -> DataLoader[dict[str, object]]:
        if self.length_bucket_batching and self.train_dataset is not None:
            widths = _dataset_approximate_widths(self.train_dataset)
            if widths is not None:
                batch_sampler = LengthBucketBatchSampler(
                    widths,
                    int(self.args.per_device_train_batch_size),
                    seed=int(self.args.seed),
                    drop_last=bool(self.args.dataloader_drop_last),
                )
                num_workers = int(self.args.dataloader_num_workers)
                return DataLoader(
                    self.train_dataset,
                    batch_sampler=batch_sampler,
                    collate_fn=self.data_collator,
                    num_workers=num_workers,
                    pin_memory=bool(self.args.dataloader_pin_memory),
                    persistent_workers=bool(
                        self.args.dataloader_persistent_workers and num_workers > 0
                    ),
                    prefetch_factor=(
                        self.args.dataloader_prefetch_factor if num_workers > 0 else None
                    ),
                    worker_init_fn=bibocr_worker_init_fn if num_workers > 0 else None,
                )
        return super().get_train_dataloader()

    def train(
        self,
        resume_from_checkpoint: str | bool | None = None,
        trial: Any = None,
        ignore_keys_for_eval: list[str] | None = None,
        **kwargs: Any,
    ) -> TrainOutput:
        if (
            self.cuda_graphs
            and resume_from_checkpoint is None
            and trial is None
            and not kwargs
            and self.args.n_gpu <= 1
            and int(self.args.gradient_accumulation_steps) == 1
            and torch.cuda.is_available()
            and not self.args.use_cpu
            and self.train_dataset is not None
        ):
            return self._fast_cuda_graph_train_loop()
        return super().train(
            resume_from_checkpoint=resume_from_checkpoint,
            trial=trial,
            ignore_keys_for_eval=ignore_keys_for_eval,
            **kwargs,
        )

    def _fast_cuda_graph_train_loop(self) -> TrainOutput:
        """Zero-sync CUDA-graphed training loop with async H2D prefetching.

        Eliminates HF Trainer/Accelerate per-step Python + GradScaler sync
        overhead (~3.5-4.0 ms/step) while keeping identical batch size, LR
        schedule, AdamW math, gradient clipping, EMA updates, per-epoch eval,
        early stopping, logging, and checkpointing.
        """
        raw_model = _unwrap_bibocr_model(self.accelerator.unwrap_model(self.model))
        device = next(raw_model.parameters()).device
        prepared_dataloader = self.get_train_dataloader()
        # Unwrap Accelerate's DataLoaderShard on single-GPU runs so batches stay on CPU
        # pinned memory: enables true async H2D overlap on h2d_stream AND zero-sync
        # CPU int32 targets for fused _cudnn_ctc_loss.
        train_dataloader = (
            getattr(prepared_dataloader, "base_dataloader", prepared_dataloader)
            if self.args.world_size <= 1
            else prepared_dataloader
        )
        steps_per_epoch = len(train_dataloader)
        if int(self.args.max_steps) > 0:
            max_steps = int(self.args.max_steps)
            num_epochs = max(1, math.ceil(max_steps / max(1, steps_per_epoch)))
        else:
            num_epochs = int(math.ceil(self.args.num_train_epochs))
            max_steps = steps_per_epoch * num_epochs

        self.create_optimizer_and_scheduler(num_training_steps=max_steps)
        assert self.optimizer is not None and self.lr_scheduler is not None

        amp_dtype: torch.dtype | None = (
            torch.bfloat16
            if self.amp_bf16
            else (torch.float16 if self.args.fp16 else None)
        )
        use_grad_scaler = bool(self.args.fp16 and not self.amp_bf16)

        # Initialize TrainerState + callbacks BEFORE capturing the optimizer/EMA CUDA graph
        # so on_train_begin callbacks (e.g. moving EMA to GPU) finalize all tensor addresses first.
        self.state.epoch = 0.0
        self.state.global_step = 0
        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_epochs
        self.state.logging_steps = max(1, int(self.args.logging_steps or 1))
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()
        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader
        self.control = self.callback_handler.on_train_begin(
            self.args, self.state, self.control
        )

        if self._cuda_graph_runner is None:
            # Static per-bucket Inductor CNN compile adds ~40-50s one-time warmup
            # across ~5-8 buckets, which pays off on long runs (and rescues eager bf16 BN),
            # while short runs start instantly in eager NHWC with zero compile overhead.
            compile_cnn_mode: str | None = (
                "default"
                if (max_steps >= 5000 or (self.amp_bf16 and max_steps >= 2000))
                else None
            )
            self._cuda_graph_runner = BibocrCUDAGraphRunner(
                raw_model,
                batch_size=int(self.args.per_device_train_batch_size),
                line_height=self.line_height,
                amp_dtype=amp_dtype,
                compile_cnn_mode=compile_cnn_mode,
            )
        runner = self._cuda_graph_runner
        runner.setup_opt_ema_graph(
            self.optimizer,
            self.ema,
            max_grad_norm=float(self.args.max_grad_norm),
            use_grad_scaler=use_grad_scaler,
            device=device,
        )

        h2d_stream = torch.cuda.Stream(device=device)
        cur_stream = torch.cuda.current_stream(device)
        logging_steps = self.state.logging_steps
        tr_loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        total_loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        steps_since_log = 0
        train_start = time.perf_counter()

        def _stage_batch_h2d(cpu_batch: dict[str, object]) -> dict[str, object]:
            img_cpu = _tensor(cpu_batch["image"], "image")
            len_cpu = _tensor(cpu_batch["image_lengths"], "image_lengths")
            tgt_cpu = _tensor(cpu_batch["targets"], "targets")
            tgt_len_cpu = _tensor(cpu_batch["target_lengths"], "target_lengths")
            out_len_cpu = raw_model.config.downscaled_sequence_lengths(len_cpu)
            # Pre-convert CPU int32 views for _cudnn_ctc_loss while GPU crunches batch i!
            tgt_i32 = tgt_cpu.to(dtype=torch.int32)
            out_len_i32 = out_len_cpu.to(dtype=torch.int32)
            tgt_len_i32 = tgt_len_cpu.to(dtype=torch.int32)
            with torch.cuda.stream(h2d_stream):
                img_gpu = img_cpu.to(device, non_blocking=True)
                len_gpu = len_cpu.to(device, non_blocking=True)
                tgt_len_f32_gpu = tgt_len_cpu.to(
                    device=device, dtype=torch.float32, non_blocking=True
                )
            return {
                "image_gpu": img_gpu,
                "image_lengths_gpu": len_gpu,
                "target_lengths_gpu": tgt_len_f32_gpu,
                "targets_cpu": tgt_i32,
                "target_lengths_cpu": tgt_len_i32,
                "out_len_cpu": out_len_i32,
                "texts": cpu_batch["texts"],
            }

        def _current_lrs() -> list[float]:
            last = self.lr_scheduler.get_last_lr()  # type: ignore[union-attr]
            return [float(v) for v in last]

        def _advance_scheduler() -> None:
            assert self.lr_scheduler is not None and self.optimizer is not None
            self.lr_scheduler.step()
            for group, lr_gpu in zip(
                self.optimizer.param_groups, runner._lr_gpu_tensors, strict=True
            ):
                group["lr"] = lr_gpu

        def _eager_fallback_step(
            staged: dict[str, object], lrs: list[float]
        ) -> tuple[Tensor, Tensor, Tensor]:
            assert self.optimizer is not None
            img_gpu = _tensor(staged["image_gpu"], "image_gpu")
            len_gpu = _tensor(staged["image_lengths_gpu"], "image_lengths_gpu")
            tgt_gpu = _tensor(staged["targets_cpu"], "targets").to(
                device=device, dtype=torch.long, non_blocking=True
            )
            tgt_len_gpu = _tensor(staged["target_lengths_cpu"], "target_lengths").to(
                device=device, dtype=torch.long, non_blocking=True
            )
            runner._bind_static_grads()
            torch._foreach_zero_(runner._static_grad_tensors)
            logits_tbc, out_len = raw_model.forward_graphable(
                img_gpu,
                len_gpu,
                amp_dtype=amp_dtype,
                use_persistent_bilstm=False,
            )
            loss = self.loss_function(logits_tbc.log_softmax(-1), tgt_gpu, out_len, tgt_len_gpu)
            loss_bwd = (
                loss * runner._grad_scale_tensor
                if runner._grad_scale_tensor is not None
                else loss
            )
            loss_bwd.backward()
            for lr_val, lr_gpu in zip(lrs, runner._lr_gpu_tensors, strict=True):
                lr_gpu.fill_(lr_val)
            assert runner._opt_ema_graph is not None
            runner._opt_ema_graph.replay()
            return loss.detach(), logits_tbc.detach(), out_len.detach()

        for epoch_idx in range(num_epochs):
            raw_model.train()
            self.control = self.callback_handler.on_epoch_begin(
                self.args, self.state, self.control
            )

            loader_iter = iter(train_dataloader)
            try:
                next_staged: dict[str, object] | None = _stage_batch_h2d(next(loader_iter))
            except StopIteration:
                next_staged = None

            step_in_epoch = 0
            while next_staged is not None:
                staged = next_staged

                # Launch GPU compute for batch i FIRST, then overlap DataLoader + H2D prefetch
                # for batch i+1 while the GPU executes batch i!
                cur_stream.wait_stream(h2d_stream)
                img_gpu = _tensor(staged["image_gpu"], "image_gpu")
                len_gpu = _tensor(staged["image_lengths_gpu"], "image_lengths_gpu")
                tgt_len_gpu = _tensor(staged["target_lengths_gpu"], "target_lengths_gpu")
                img_gpu.record_stream(cur_stream)
                len_gpu.record_stream(cur_stream)
                tgt_len_gpu.record_stream(cur_stream)

                lrs = _current_lrs()
                if runner.can_handle(img_gpu):
                    loss, logits_tbc, out_len = runner.full_training_step(
                        img_gpu,
                        len_gpu,
                        self.loss_function,
                        targets_cpu=_tensor(staged["targets_cpu"], "targets_cpu"),
                        out_len_cpu=_tensor(staged["out_len_cpu"], "out_len_cpu"),
                        target_lengths_cpu=_tensor(
                            staged["target_lengths_cpu"], "target_lengths_cpu"
                        ),
                        target_lengths_gpu=tgt_len_gpu,
                        lrs=lrs,
                    )
                else:
                    loss, logits_tbc, out_len = _eager_fallback_step(staged, lrs)

                _advance_scheduler()
                tr_loss_accum.add_(loss)
                total_loss_accum.add_(loss)
                steps_since_log += 1
                step_in_epoch += 1
                self.state.global_step += 1
                self.state.epoch = epoch_idx + step_in_epoch / max(1, steps_per_epoch)

                is_log_step = self.state.global_step % logging_steps == 0
                is_done = self.state.global_step >= max_steps

                # Overlap next batch fetch + H2D copy behind GPU compute of batch i!
                if not is_done:
                    try:
                        next_staged = _stage_batch_h2d(next(loader_iter))
                    except StopIteration:
                        next_staged = None
                else:
                    next_staged = None

                if is_log_step:
                    texts = [str(text) for text in staged["texts"]]  # type: ignore[union-attr]
                    decoded = self.codec.decode_logits(logits_tbc.transpose(0, 1), out_len)
                    self.latest_train_text_metrics = compute_text_metrics(texts, decoded)
                    avg_loss = float(tr_loss_accum.item()) / max(1, steps_since_log)
                    tr_loss_accum.zero_()
                    steps_since_log = 0
                    self.latest_train_loss = avg_loss
                    self.latest_learning_rate = lrs[0]
                    log_payload: dict[str, float] = {
                        "loss": avg_loss,
                        "learning_rate": lrs[0],
                        "epoch": float(self.state.epoch),
                    }
                    if runner.last_grad_norm is not None:
                        log_payload["grad_norm"] = float(runner.last_grad_norm.item())
                    self.log(log_payload)

                if is_done:
                    break

            if self.state.global_step >= max_steps and int(self.args.max_steps) > 0:
                break

            self.state.epoch = float(epoch_idx + 1)
            self.control = self.callback_handler.on_epoch_end(
                self.args, self.state, self.control
            )

            # Per-epoch evaluation + best checkpoint tracking (mirrors HF Trainer).
            eval_metrics: dict[str, float] | None = None
            if str(self.args.eval_strategy) != "no" and self.eval_dataset is not None:
                eval_metrics = self.evaluate()
                metric_key = self.args.metric_for_best_model or "eval_loss"
                if not metric_key.startswith("eval_"):
                    metric_key = f"eval_{metric_key}"
                metric_val = eval_metrics.get(metric_key)
            else:
                metric_val = None

            if str(self.args.save_strategy) != "no":
                # Temporarily restore float LRs so checkpoint serialization matches HF Trainer.
                saved_gpu_lrs = list(runner._lr_gpu_tensors)
                cur_lrs = _current_lrs()
                for group, lr_v in zip(self.optimizer.param_groups, cur_lrs, strict=True):
                    group["lr"] = lr_v
                try:
                    self._save_checkpoint(self.model, trial=None)
                finally:
                    for group, lr_gpu in zip(
                        self.optimizer.param_groups, saved_gpu_lrs, strict=True
                    ):
                        group["lr"] = lr_gpu
                ckpt_dir = str(
                    Path(self.args.output_dir)
                    / f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
                )
                if metric_val is not None:
                    is_better = (
                        self.state.best_metric is None
                        or (
                            metric_val > self.state.best_metric
                            if self.args.greater_is_better
                            else metric_val < self.state.best_metric
                        )
                    )
                    if is_better:
                        self.state.best_metric = float(metric_val)
                        self.state.best_model_checkpoint = ckpt_dir
                self._rotate_checkpoints(use_mtime=False, output_dir=self.args.output_dir)

            if self.control.should_training_stop:
                break

        train_runtime = max(1e-6, time.perf_counter() - train_start)
        final_train_loss = float(total_loss_accum.item()) / max(1, self.state.global_step)
        summary_metrics = {
            "train_runtime": train_runtime,
            "train_samples_per_second": (
                self.state.global_step * int(self.args.per_device_train_batch_size) / train_runtime
            ),
            "train_steps_per_second": self.state.global_step / train_runtime,
            "train_loss": final_train_loss,
            "epoch": float(self.state.epoch or 0.0),
        }
        self.log(summary_metrics)
        self.control = self.callback_handler.on_train_end(
            self.args, self.state, self.control
        )
        return TrainOutput(self.state.global_step, final_train_loss, summary_metrics)

    def _get_dataloader(self, *args: Any, **kwargs: Any) -> DataLoader[dict[str, object]]:
        dataloader = super()._get_dataloader(*args, **kwargs)
        if self.args.dataloader_num_workers > 0:
            base = getattr(dataloader, "base_dataloader", dataloader)
            existing = getattr(base, "worker_init_fn", None)
            if not isinstance(existing, _ChainedWorkerInit):
                base.worker_init_fn = _ChainedWorkerInit(existing)
        return dataloader

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, object],
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor:
        if (
            self.cuda_graphs
            and self.args.n_gpu <= 1
            and self.current_gradient_accumulation_steps == 1
        ):
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()
            prepared = self._prepare_inputs(inputs)
            image = _tensor(prepared["image"], "image")
            if image.is_cuda:
                if self._cuda_graph_runner is None:
                    raw_model = _unwrap_bibocr_model(self.accelerator.unwrap_model(model))
                    amp_dtype: torch.dtype | None = (
                        torch.bfloat16
                        if self.amp_bf16
                        else (torch.float16 if self.args.fp16 else None)
                    )
                    self._cuda_graph_runner = BibocrCUDAGraphRunner(
                        raw_model,
                        batch_size=int(self.args.per_device_train_batch_size),
                        line_height=self.line_height,
                        amp_dtype=amp_dtype,
                    )
                if self._cuda_graph_runner.can_handle(image):
                    grad_scaler = (
                        getattr(self.accelerator, "scaler", None) if self.args.fp16 else None
                    )
                    loss, logits_tbc, out_len = self._cuda_graph_runner.forward_and_backward(
                        image,
                        _tensor(prepared["image_lengths"], "image_lengths"),
                        self.loss_function,
                        _tensor(prepared["targets"], "targets"),
                        _tensor(prepared["target_lengths"], "target_lengths"),
                        grad_scaler=grad_scaler,
                    )
                    logging_steps = max(1, int(self.args.logging_steps or 1))
                    if (self.state.global_step + 1) % logging_steps == 0:
                        texts = [str(text) for text in prepared["texts"]]
                        decoded = self.codec.decode_logits(logits_tbc.transpose(0, 1), out_len)
                        self.latest_train_text_metrics = compute_text_metrics(texts, decoded)
                        self.latest_train_loss = float(loss.detach().cpu())
                        if self.optimizer is not None:
                            self.latest_learning_rate = float(self.optimizer.param_groups[0]["lr"])
                    return loss
            return super().training_step(model, prepared, num_items_in_batch=num_items_in_batch)
        return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, object],
        return_outputs: bool = False,
        num_items_in_batch: Tensor | int | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        del num_items_in_batch
        image = _tensor(inputs["image"], "image")
        image_lengths = _tensor(inputs["image_lengths"], "image_lengths")
        if self.amp_bf16:
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=image.device.type == "cuda"
            ):
                outputs = model(image, image_lengths=image_lengths)
            logits = outputs["logits"].float()
            outputs = {**outputs, "logits": logits}
        else:
            outputs = model(image, image_lengths=image_lengths)
            logits = outputs["logits"]
        loss = self.loss_function(
            logits.log_softmax(-1).transpose(0, 1),
            _tensor(inputs["targets"], "targets"),
            outputs["out_len"],
            _tensor(inputs["target_lengths"], "target_lengths"),
        )
        logging_steps = max(1, int(self.args.logging_steps or 1))
        if model.training and (self.state.global_step + 1) % logging_steps == 0:
            texts = [str(text) for text in inputs["texts"]]
            decoded = self.codec.decode_logits(logits, outputs["out_len"])
            self.latest_train_text_metrics = compute_text_metrics(texts, decoded)
            self.latest_train_loss = float(loss.detach().cpu())
            if self.optimizer is not None:
                self.latest_learning_rate = float(self.optimizer.param_groups[0]["lr"])
        if return_outputs:
            return loss, outputs
        return loss

    def prediction_step(
        self,
        model: BibocrTorchModel,
        inputs: dict[str, object],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[Tensor | None, Tensor | tuple[Tensor, Tensor] | None, Tensor | None]:
        del ignore_keys
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
        if prediction_loss_only:
            return loss.detach(), None, None
        return (
            loss.detach(),
            (outputs["logits"].detach(), outputs["out_len"].detach()),
            _tensor(inputs["labels"], "labels").detach(),
        )

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        normalized = dict(logs)
        if "loss" in normalized:
            normalized["train_loss"] = normalized.pop("loss")
        if isinstance(normalized.get("train_loss"), int | float):
            self.latest_train_loss = float(normalized["train_loss"])
        if isinstance(normalized.get("learning_rate"), int | float):
            self.latest_learning_rate = float(normalized["learning_rate"])
        if "eval_loss" in normalized:
            if self.latest_train_loss is not None:
                normalized.setdefault("train_loss", self.latest_train_loss)
            if self.latest_learning_rate is not None:
                normalized.setdefault("learning_rate", self.latest_learning_rate)
        if self.latest_train_text_metrics is not None:
            normalized.update(
                {
                    f"train_{name}": self.latest_train_text_metrics[name]
                    for name in TRAIN_OCR_METRIC_NAMES
                }
            )
        super().log(normalized, start_time)

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Evaluate EMA weights while retaining raw weights for checkpoint resumes.

        Combined and multilingual val splits also report per-language metrics.
        A single-language val set is already covered by ``eval_*``, so the
        extra ``eval_<language>_*`` pass is skipped.
        """
        model = _unwrap_bibocr_model(self.accelerator.unwrap_model(self.model))
        raw_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        model.load_state_dict(self.ema.model.state_dict())
        try:
            metrics = super().evaluate(*args, **kwargs)
            language_metrics = self._language_eval_metrics()
            if language_metrics:
                self.log(language_metrics)
                metrics.update(language_metrics)
            self._print_eval_ctc_steps()
            return metrics
        finally:
            model.load_state_dict(raw_state)

    def _print_eval_ctc_steps(self, n_lines: int = 3, top_k: int = 3) -> None:
        """Print greedy CTC softmax rivals for a few val lines while EMA weights are loaded."""
        dataset = self.eval_dataset
        if dataset is None or len(dataset) == 0:
            return
        model = _unwrap_bibocr_model(self.accelerator.unwrap_model(self.model))
        device = next(model.parameters()).device
        report = ctc_step_report(model, dataset, self.codec, device, n_lines=n_lines, top_k=top_k)
        if not report:
            return
        print(report)
        epoch = self.state.epoch if self.state.epoch is not None else 0
        write_ctc_step_report(
            report,
            Path(self.args.output_dir)
            / "eval_ctc_steps"
            / f"epoch-{epoch:g}-step-{self.state.global_step}.txt",
        )

    def _language_eval_metrics(self) -> dict[str, float]:
        if len(self.language_eval_datasets) < 2:
            return {}
        language_metrics: dict[str, float] = {}
        for language, dataset in self.language_eval_datasets.items():
            output = self.evaluation_loop(
                self._language_eval_dataloader(language, dataset),
                description=f"{language} evaluation",
                prediction_loss_only=True if self.compute_metrics is None else None,
                metric_key_prefix=f"eval_{language}",
            )
            language_metrics.update(output.metrics)
        return language_metrics

    def _language_eval_dataloader(
        self, language: str, dataset: Dataset[dict[str, object]]
    ) -> DataLoader[dict[str, object]]:
        cache_key = f"language_{language}"
        cached = getattr(self, "_eval_dataloaders", {}).get(cache_key)
        if cached is not None and self.args.dataloader_persistent_workers:
            return cached
        return self._get_dataloader(
            dataset=dataset,
            description=f"{language} evaluation",
            batch_size=self.args.eval_batch_size,
            sampler_fn=self._get_eval_sampler,
            dataloader_key=cache_key,
        )

    def _save(
        self, output_dir: str | None = None, state_dict: dict[str, Tensor] | None = None
    ) -> None:
        if state_dict is None:
            state_dict = self.model.state_dict()
        # safetensors requires NCHW-contiguous tensors; channels_last CNN weights are NHWC.
        contiguous_state = {name: value.contiguous() for name, value in state_dict.items()}
        super()._save(output_dir, state_dict=contiguous_state)

    def _save_checkpoint(self, model: nn.Module, trial: Any) -> None:
        super()._save_checkpoint(model, trial)
        if not self.is_world_process_zero():
            return
        checkpoint_dir = Path(self.args.output_dir) / (
            f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        )
        torch.save(self.ema.model.state_dict(), checkpoint_dir / _EMA_FILENAME)
        _write_metadata(
            checkpoint_dir / _METADATA_FILENAME,
            self.codec,
            self.line_height,
            self.temperature,
            self.lstm_layers,
        )

    def _load_from_checkpoint(
        self, resume_from_checkpoint: str, model: nn.Module | None = None
    ) -> None:
        super()._load_from_checkpoint(resume_from_checkpoint, model)
        ema_path = Path(resume_from_checkpoint) / _EMA_FILENAME
        if not ema_path.is_file():
            raise ValueError(f"Bibocr Trainer checkpoint is missing EMA state: {ema_path}.")
        self.ema.model.load_state_dict(torch.load(ema_path, map_location="cpu", weights_only=True))

    def load_ema_checkpoint(self, checkpoint: Path) -> None:
        """Load the EMA weights selected by Hugging Face best-checkpoint tracking."""
        self.ema.model.load_state_dict(
            torch.load(checkpoint / _EMA_FILENAME, map_location="cpu", weights_only=True)
        )


def train_bibocr(
    data_root: Path,
    output_dir: Path,
    settings: BibocrTrainingSettings,
    *,
    report: Callable[[dict[str, float]], None] | None = None,
) -> tuple[BibocrTorchModel, CharacterCodec, dict[str, float]]:
    """Train or fine-tune Bibocr through Hugging Face Trainer and save ``best.pt``."""
    if settings.mode not in {"train", "finetune"}:
        raise ValueError("Bibocr training.mode must be 'train' or 'finetune'.")
    if settings.logging_steps <= 0:
        raise ValueError("Bibocr logging_steps must be greater than zero.")
    if not 0.0 <= settings.warmup_ratio < 1.0:
        raise ValueError(
            "Bibocr warmup_ratio must be greater than or equal to zero and less than one."
        )
    if settings.checkpoint_top_k <= 0:
        raise ValueError("Bibocr checkpoint_top_k must be greater than zero.")
    if settings.early_stopping_patience is not None and settings.early_stopping_patience <= 0:
        raise ValueError("Bibocr early_stopping_patience must be greater than zero or null.")
    if settings.early_stopping_min_delta < 0.0:
        raise ValueError("Bibocr early_stopping_min_delta must be greater than or equal to zero.")

    train_samples = collect_samples(data_root, settings.train_split)
    if not train_samples:
        raise ValueError(f"No Bibocr training samples found in {data_root}.")
    validation_samples = collect_samples(data_root, settings.validation_split)
    model, codec = _initial_model([*train_samples, *validation_samples], settings)
    train_lines = BibocrLineDataset(
        data_root,
        settings.train_split,
        codec,
        settings.line_height,
        center_normalization=settings.center_normalization,
        cache_images_in_ram=settings.cache_images_in_ram,
    )
    if settings.mode == "train":
        train_lines = repeat_syriac_2024_train(train_lines)
    train_dataset = BibocrAugmentedDataset(
        train_lines,
        settings.copies,
        probability=settings.augmentation_probability,
        operations_per_copy=settings.operations_per_copy,
    )
    validation_dataset = BibocrLineDataset(
        data_root,
        settings.validation_split,
        codec,
        settings.line_height,
        center_normalization=settings.center_normalization,
        cache_images_in_ram=settings.cache_images_in_ram,
    )
    language_eval_datasets = {
        language: Subset(validation_dataset, indices)
        for language, indices in language_indices(
            [sample.language for sample in validation_dataset.samples]
        ).items()
    }

    # The architecture has lazy LSTM and classifier layers, which must exist
    # before Trainer creates its optimizer or restores a checkpoint.
    _materialize_model(model, collate_ctc([train_dataset[0]]), torch.device("cpu"))
    ema = ExponentialMovingAverage(model, settings.ema_decay)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_device = _resolve_device(settings.device)
    use_amp_bf16 = settings.amp_bf16
    if use_amp_bf16 and resolved_device.type == "cuda" and not torch.cuda.is_bf16_supported():
        LOGGER.warning("CUDA device does not support bfloat16; disabling amp_bf16.")
        use_amp_bf16 = False
    if resolved_device.type == "cuda":
        # Allow TF32 Tensor Cores for fp32 cuDNN/matmul paths on Ampere+ GPUs.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    training_args_kwargs: dict[str, Any] = {}
    if resolved_device.type == "cuda":
        training_args_kwargs["optim"] = "adamw_torch_fused"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=settings.epochs,
        per_device_train_batch_size=settings.batch_size,
        per_device_eval_batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        weight_decay=settings.weight_decay,
        max_grad_norm=5.0,
        warmup_ratio=settings.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_strategy="steps",
        logging_steps=settings.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=settings.checkpoint_top_k,
        load_best_model_at_end=True,
        metric_for_best_model="eval_cer",
        greater_is_better=False,
        dataloader_num_workers=settings.workers,
        dataloader_persistent_workers=settings.workers > 0,
        dataloader_prefetch_factor=8 if settings.workers > 0 else None,
        dataloader_pin_memory=resolved_device.type == "cuda",
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=[],
        seed=settings.seed,
        use_cpu=resolved_device.type == "cpu",
        fp16=(resolved_device.type == "cuda") and not use_amp_bf16,
        **training_args_kwargs,
    )
    # Per-epoch evaluation above produces the eval_cer our EarlyStoppingCallback reads.
    callbacks: list[TrainerCallback] = [_EMACallback(ema), _ReportCallback(report)]
    if settings.early_stopping_patience is not None:
        callbacks.append(
            EarlyStoppingCallback(
                patience=settings.early_stopping_patience,
                min_delta=settings.early_stopping_min_delta,
            )
        )
    trainer = BibocrTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collate_ctc,
        compute_metrics=lambda prediction: _compute_ctc_metrics(prediction, codec),
        codec=codec,
        ema=ema,
        line_height=settings.line_height,
        temperature=settings.temperature,
        language_eval_datasets=language_eval_datasets,
        amp_bf16=use_amp_bf16,
        torch_compile=settings.torch_compile,
        cuda_graphs=(
            settings.cuda_graphs
            and resolved_device.type == "cuda"
            and not settings.torch_compile
        ),
        length_bucket_batching=settings.length_bucket_batching,
        callbacks=callbacks,
    )
    resume_checkpoint = _trainer_checkpoint(settings)
    if report is not None:
        length_charts = {"step": 0.0, "epoch": 0.0}
        length_charts.update(
            {
                f"train_{key}": value
                for key, value in compute_reference_length_counts(
                    [sample.text for sample in train_samples]
                ).items()
            }
        )
        length_charts.update(
            {
                f"eval_{key}": value
                for key, value in compute_reference_length_counts(
                    [sample.text for sample in validation_samples]
                ).items()
            }
        )
        report(length_charts)
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)

    best_checkpoint = (
        Path(trainer.state.best_model_checkpoint)
        if trainer.state.best_model_checkpoint is not None
        else None
    )
    if best_checkpoint is not None:
        trainer.load_ema_checkpoint(best_checkpoint)
    ema.model.eval()
    ema_device = next(ema.model.parameters()).device
    save_bibocr_checkpoint(
        output_dir / "best.pt",
        ema.model.cpu(),
        charset=codec.charset,
        line_height=settings.line_height,
        temperature=ema.model.config.temperature,
        text_order=codec.text_order,
        center_normalization=settings.center_normalization,
    )
    ema.model.to(ema_device)
    best_metrics = _best_metrics(trainer.state.log_history)
    return ema.model, codec, best_metrics


@torch.no_grad()
def evaluate_model(
    model: BibocrTorchModel,
    loader: DataLoader[dict[str, object]],
    codec: CharacterCodec,
    device: torch.device,
    loss_function: nn.CTCLoss | None = None,
) -> dict[str, float]:
    """Evaluate a model using CTC-decoded line transcription metrics."""
    model.eval()
    predictions: list[str] = []
    references: list[str] = []
    losses: list[float] = []
    for batch in loader:
        loss, decoded, texts = _batch_loss(model, batch, codec, device, loss_function)
        predictions.extend(decoded)
        references.extend(texts)
        if loss_function is not None:
            losses.append(float(loss.cpu()))
    metrics = compute_text_metrics(references, predictions)
    metrics.update(compute_sequence_length_metrics(references, predictions))
    if losses:
        metrics["loss"] = sum(losses) / len(losses)
    return metrics


def _initial_model(
    samples: list[object], settings: BibocrTrainingSettings
) -> tuple[BibocrTorchModel, CharacterCodec]:
    resume_checkpoint = _trainer_checkpoint(settings)
    if resume_checkpoint is not None:
        metadata = _read_metadata(resume_checkpoint / _METADATA_FILENAME)
        resumed_line_height = metadata.get("line_height")
        if (
            not isinstance(resumed_line_height, int)
            or isinstance(resumed_line_height, bool)
            or resumed_line_height != settings.line_height
        ):
            raise ValueError(
                "Resumed line height must match the checkpoint: "
                f"{resumed_line_height}, received {settings.line_height}."
            )
        configured_text_order = require_text_order(settings.text_order)
        resumed_text_order = require_text_order(metadata.get(TEXT_ORDER_KEY, "logical"))
        if configured_text_order != resumed_text_order:
            LOGGER.warning(
                "Resuming checkpoint %s with checkpoint text_order=%r instead of configured "
                "text_order=%r to keep mid-run targets consistent.",
                resume_checkpoint,
                resumed_text_order,
                configured_text_order,
            )
        codec = CharacterCodec(tuple(metadata["charset"]), resumed_text_order)
        return (
            MODEL_CLASS(
                default_model_config(
                    classes=codec.classes,
                    temperature=float(metadata["temperature"]),
                    lstm_layers=_metadata_lstm_layers(metadata),
                    dropout_rate=settings.dropout_rate,
                    conv0_filters=settings.conv0_filters,
                    conv1_filters=settings.conv1_filters,
                )
            ),
            codec,
        )
    if settings.mode == "finetune":
        if settings.checkpoint is None:
            raise ValueError("Fine-tuning requires training.checkpoint.")
        model, metadata = load_bibocr_checkpoint(
            settings.checkpoint, dropout_rate=settings.dropout_rate
        )
        if metadata.line_height != settings.line_height:
            raise ValueError(
                "Fine-tuning line height must match the checkpoint: "
                f"{metadata.line_height}, received {settings.line_height}."
            )
        configured_text_order = require_text_order(settings.text_order)
        if metadata.text_order != configured_text_order:
            LOGGER.warning(
                "Fine-tuning checkpoint %s trained with text_order=%r using configured "
                "text_order=%r; training targets will use %r.",
                settings.checkpoint,
                metadata.text_order,
                configured_text_order,
                configured_text_order,
            )
        codec = CharacterCodec(metadata.charset, configured_text_order)
        unsupported = sorted(
            {
                character
                for sample in samples
                for text in (sample.text, codec.to_target_order(sample.text))
                for character in text
            }
            - set(codec.charset)
        )
        if unsupported:
            model, codec = _expand_checkpoint_charset(
                model,
                codec,
                unsupported,
                line_height=settings.line_height,
            )
        return model, codec
    codec = CharacterCodec.from_texts(
        (sample.text for sample in samples), text_order=settings.text_order
    )
    return (
        MODEL_CLASS(
            default_model_config(
                classes=codec.classes,
                temperature=settings.temperature,
                lstm_layers=settings.lstm_layers,
                dropout_rate=settings.dropout_rate,
                conv0_filters=settings.conv0_filters,
                conv1_filters=settings.conv1_filters,
            )
        ),
        codec,
    )


def _expand_checkpoint_charset(
    model: BibocrTorchModel,
    codec: CharacterCodec,
    additional_characters: list[str],
    *,
    line_height: int,
) -> tuple[BibocrTorchModel, CharacterCodec]:
    """Extend a pretrained checkpoint's classifier without changing known outputs."""
    expanded_charset = (*codec.charset, *additional_characters)
    lstm_layers = sum(layer.kind == "bilstm" for layer in model.config.layers)
    dropout_rate = next(
        (
            float(layer.rate)
            for layer in model.config.layers
            if layer.kind == "dropout" and layer.rate is not None
        ),
        0.3,
    )
    conv_filters = [
        int(layer.filters)
        for layer in model.config.layers
        if layer.kind == "conv2d" and layer.filters is not None
    ]
    if len(conv_filters) != 2:
        raise ValueError(
            "Cannot expand a Bibocr checkpoint without exactly two convolution blocks."
        )
    expanded_model = MODEL_CLASS(
        default_model_config(
            classes=len(expanded_charset),
            temperature=model.config.temperature,
            lstm_layers=lstm_layers,
            dropout_rate=dropout_rate,
            conv0_filters=conv_filters[0],
            conv1_filters=conv_filters[1],
        )
    )
    expanded_model.eval()
    with torch.no_grad():
        expanded_model(
            torch.zeros((1, 8, line_height, 1), dtype=torch.float32),
            image_lengths=torch.tensor([8]),
        )

    if not isinstance(model.logits, nn.Linear) or not isinstance(expanded_model.logits, nn.Linear):
        raise TypeError("Bibocr classifier must be materialized before extending its charset.")
    with torch.no_grad():
        source_state = model.state_dict()
        expanded_state = expanded_model.state_dict()
        for name, value in expanded_state.items():
            if name in {"logits.weight", "logits.bias"}:
                continue
            source_value = source_state.get(name)
            if source_value is None or source_value.shape != value.shape:
                raise ValueError(f"Cannot expand incompatible pretrained parameter: {name}.")
            value.copy_(source_value)

        known_characters = len(codec.charset) - 1
        expanded_model.logits.weight[:known_characters].copy_(
            model.logits.weight[:known_characters]
        )
        expanded_model.logits.bias[:known_characters].copy_(model.logits.bias[:known_characters])
        expanded_model.logits.weight[-1].copy_(model.logits.weight[-1])
        expanded_model.logits.bias[-1].copy_(model.logits.bias[-1])
        expanded_model.logits.weight[known_characters:-1].zero_()
        expanded_model.logits.bias[known_characters:-1].fill_(
            float(model.logits.bias[:known_characters].mean())
        )

    return expanded_model, CharacterCodec(expanded_charset, codec.text_order)


def _trainer_checkpoint(settings: BibocrTrainingSettings) -> Path | None:
    checkpoint = settings.checkpoint
    if (
        settings.mode == "train"
        and checkpoint is not None
        and checkpoint.is_dir()
        and (checkpoint / "trainer_state.json").is_file()
    ):
        return checkpoint
    return None


def _compute_ctc_metrics(prediction: Any, codec: CharacterCodec) -> dict[str, float]:
    logits, output_lengths = prediction.predictions
    hypotheses = codec.decode_logits(
        torch.as_tensor(logits),
        torch.as_tensor(output_lengths),
    )
    labels = torch.as_tensor(prediction.label_ids)
    references = [
        "".join(codec.charset[int(token)] for token in row.tolist() if token > 0) for row in labels
    ]
    metrics = compute_text_metrics(references, hypotheses)
    metrics.update(compute_sequence_length_metrics(references, hypotheses))
    return metrics


def _best_metrics(history: list[dict[str, Any]]) -> dict[str, float]:
    evaluations = [
        metrics for metrics in history if isinstance(metrics.get("eval_cer"), int | float)
    ]
    if not evaluations:
        raise RuntimeError("Bibocr training did not produce evaluation metrics.")
    best = min(evaluations, key=lambda metrics: float(metrics["eval_cer"]))
    return {
        key: float(value)
        for key, value in best.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }


def _write_metadata(
    path: Path,
    codec: CharacterCodec,
    line_height: int,
    temperature: float,
    lstm_layers: int,
) -> None:
    path.write_text(
        json.dumps(
            {
                "charset": codec.charset,
                "line_height": line_height,
                "temperature": temperature,
                "lstm_layers": lstm_layers,
                TEXT_ORDER_KEY: codec.text_order,
            }
        ),
        encoding="utf-8",
    )


def _read_metadata(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"Bibocr Trainer checkpoint is missing metadata: {path}.")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid Bibocr Trainer checkpoint metadata: {path}.")
    return metadata


def _metadata_lstm_layers(metadata: dict[str, object]) -> int:
    lstm_layers = metadata.get("lstm_layers", 1)
    if not isinstance(lstm_layers, int) or isinstance(lstm_layers, bool) or lstm_layers < 1:
        raise ValueError("Bibocr Trainer checkpoint has an invalid LSTM layer count.")
    return lstm_layers


def _materialize_model(
    model: BibocrTorchModel, batch: dict[str, object], device: torch.device
) -> None:
    image = _tensor(batch["image"], "image").to(device, non_blocking=device.type == "cuda")
    lengths = _tensor(batch["image_lengths"], "image_lengths").to(
        device, non_blocking=device.type == "cuda"
    )
    with torch.no_grad():
        model(image, image_lengths=lengths)


def _batch_loss(
    model: BibocrTorchModel,
    batch: dict[str, object],
    codec: CharacterCodec,
    device: torch.device,
    loss_function: nn.CTCLoss | None,
) -> tuple[Tensor, list[str], list[str]]:
    pinned = device.type == "cuda"
    image = _tensor(batch["image"], "image").to(device, non_blocking=pinned)
    image_lengths = _tensor(batch["image_lengths"], "image_lengths").to(device, non_blocking=pinned)
    targets = _tensor(batch["targets"], "targets").to(device, non_blocking=pinned)
    target_lengths = _tensor(batch["target_lengths"], "target_lengths").to(
        device, non_blocking=pinned
    )
    outputs = model(image, image_lengths=image_lengths)
    output_lengths = outputs["out_len"]
    logits = outputs["logits"]
    if loss_function is None:
        loss = torch.zeros((), device=device)
    else:
        loss = loss_function(
            logits.log_softmax(-1).transpose(0, 1), targets, output_lengths, target_lengths
        )
    texts = [str(value) for value in batch["texts"]]
    return loss, codec.decode_logits(logits, output_lengths), texts


def _tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"Bibocr batch {name} must be a Tensor.")
    return value


def _dataset_approximate_widths(dataset: Dataset[dict[str, object]]) -> list[int] | None:
    """Extract per-index approximate line widths without reading images from disk."""
    if isinstance(dataset, BibocrAugmentedDataset):
        base_widths = _dataset_approximate_widths(dataset.dataset)
        if base_widths is None:
            return None
        reps = dataset._variants_per_sample
        return [w for w in base_widths for _ in range(reps)]
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        base_widths = _dataset_approximate_widths(dataset.dataset)  # type: ignore[arg-type]
        if base_widths is None:
            return None
        return [base_widths[i] for i in dataset.indices]  # type: ignore[attr-defined]
    if isinstance(dataset, BibocrLineDataset):
        if dataset._packed_widths is not None:
            return [int(w) for w in dataset._packed_widths.tolist()]
        # Approximate from character count when images aren't cached in RAM.
        return [max(1, len(sample.text)) for sample in dataset.samples]
    return None


def _resolve_device(configured: str) -> torch.device:
    if configured == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(configured)
