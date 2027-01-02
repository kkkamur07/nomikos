"""Bucketed CUDA Graph training runner for BibOCR CNN-BiLSTM models.

On Ampere+ GPUs (A100/L4/A6000/H100), BibOCR training is accelerated with:
1. Width-bucketed CUDA Graphs capturing CNN (`channels_last` + optional compiled
   encoder) + NVRTC Persistent TensorCore BiLSTM (or cuDNN unpacked fallback) +
   classifier forward and backward passes.
2. Fused cuDNN CTC loss (`torch._cudnn_ctc_loss`) consuming CPU `int32` targets
   directly (zero H2D target transfer, zero D2H sync, zero separate log_softmax,
   exact `<1e-6` parity with `nn.CTCLoss(zero_infinity=True)`, 3.5x-4.2x faster).
3. Captured post-backward Optimizer + GradScaler + GradClip + EMA CUDA Graph
   (zero host syncs per step for both `fp16` and `amp_bf16`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .model import BibocrTorchModel
from .persistent_bilstm import (
    launch_ctc_postprocess,
    launch_fused_conditional_ema,
    launch_fused_grad_clip,
)

LOGGER = logging.getLogger(__name__)

_SMALL_BUCKET_STEP = 32
_LARGE_BUCKET_STEP = 64
_SMALL_BUCKET_LIMIT = 512
_DEFAULT_MAX_BUCKETS = 24
_DEFAULT_MAX_WIDTH = 2048


def bucket_width(width: int) -> int:
    """Round an image width up to a clean multiple of 4 (32 for <=512, 64 above)."""
    if width <= _SMALL_BUCKET_LIMIT:
        step = _SMALL_BUCKET_STEP
    else:
        step = _LARGE_BUCKET_STEP
    return max(step, ((width + step - 1) // step) * step)


@dataclass
class _CapturedBucket:
    width: int
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph
    static_image: Tensor
    static_lengths: Tensor
    static_logits: Tensor  # (T, B, C) float32
    static_out_len: Tensor  # (B,) long
    static_grad_logits: Tensor  # (T, B, C) float32
    t_idx: Tensor  # (T, 1) long
    last_raw_width: int = 0


class BibocrCUDAGraphRunner:
    """Capture and replay bucketed forward/backward + optimizer/EMA CUDA graphs."""

    def __init__(
        self,
        model: BibocrTorchModel,
        *,
        batch_size: int,
        line_height: int,
        amp_dtype: torch.dtype | None,
        max_buckets: int = _DEFAULT_MAX_BUCKETS,
        max_width: int = _DEFAULT_MAX_WIDTH,
        compile_cnn_mode: str | None = None,
        use_persistent_bilstm: bool = True,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.line_height = line_height
        self.amp_dtype = amp_dtype
        self.max_buckets = max_buckets
        self.max_width = max_width
        self.compile_cnn_mode = compile_cnn_mode
        self.use_persistent_bilstm = use_persistent_bilstm
        self._pool = torch.cuda.graph_pool_handle()
        self._capture_stream = torch.cuda.Stream()
        self._buckets: dict[int, _CapturedBucket] = {}
        self._static_grads: list[tuple[nn.Parameter, Tensor]] | None = None
        self._static_grad_tensors: list[Tensor] = []
        self._initialized = False
        self._compiled_enc_fn: Callable[[Tensor], Tensor] | None = None
        self._cnn_compile_failed = False

        # Captured post-backward (unscale + clip + AdamW + EMA + update_scale) graph state.
        self._opt_ema_graph: torch.cuda.CUDAGraph | None = None
        self._lr_gpu_tensors: list[Tensor] = []
        self._grad_scale_tensor: Tensor | None = None
        self._found_inf_tensor: Tensor | None = None
        self._growth_tracker_tensor: Tensor | None = None
        self._inv_scale_tensor: Tensor | None = None
        self._static_grad_norm: Tensor | None = None
        self._norm_sq_buf: Tensor | None = None
        self._tgt_lens_gpu_buf: Tensor | None = None
        self._loss_scalar_buf: Tensor | None = None
        self._ema_meta: tuple[Tensor, Tensor, Tensor, int, int] | None = None
        self._grad_clip_meta: tuple[Tensor, Tensor, int, int] | None = None
        self._opt_ema_keepalive: list[Tensor] = []

    def can_handle(self, image: Tensor) -> bool:
        """Return True when the batch fits within the graphable shape bounds."""
        if not image.is_cuda or image.ndim != 4:
            return False
        if image.shape[0] != self.batch_size or image.shape[2] != self.line_height:
            return False
        w_bucket = bucket_width(int(image.shape[1]))
        if w_bucket > self.max_width:
            return False
        if w_bucket not in self._buckets and len(self._buckets) >= self.max_buckets:
            return False
        return True

    def _ensure_initialized(self, device: torch.device) -> None:
        if not self._initialized:
            self.model.to_channels_last_encoder()
            self.model.flatten_bilstm_directions()
            self._initialized = True
        if self._static_grads is None:
            pairs: list[tuple[nn.Parameter, Tensor]] = []
            for param in self.model.parameters():
                if param.requires_grad:
                    grad_buf = torch.zeros_like(param, device=device)
                    param.grad = grad_buf
                    pairs.append((param, grad_buf))
            self._static_grads = pairs
            self._static_grad_tensors = [grad for _, grad in pairs]
        if self._tgt_lens_gpu_buf is None:
            self._tgt_lens_gpu_buf = torch.ones(
                (self.batch_size,), device=device, dtype=torch.float32
            )
        if self._loss_scalar_buf is None:
            self._loss_scalar_buf = torch.zeros((), device=device, dtype=torch.float32)

    def _bind_static_grads(self) -> None:
        assert self._static_grads is not None
        for param, grad_buf in self._static_grads:
            param.grad = grad_buf

    def _maybe_compile_cnn(self, static_image: Tensor) -> Callable[[Tensor], Tensor] | None:
        if not self.compile_cnn_mode or self._cnn_compile_failed:
            return None
        try:
            if self._compiled_enc_fn is None:
                if hasattr(torch, "_inductor") and hasattr(torch._inductor, "config"):
                    torch._inductor.config.layout_optimization = True
                    torch._inductor.config.force_layout_optimization = True
                    torch._inductor.config.max_autotune_gemm_backends = "ATEN,TRITON"
                if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                    # Allow up to max_buckets static bucket width specializations!
                    torch._dynamo.config.cache_size_limit = max(
                        int(torch._dynamo.config.cache_size_limit), self.max_buckets + 8
                    )
                self._compiled_enc_fn = torch.compile(
                    self.model._encoder_forward,
                    mode=self.compile_cnn_mode,
                    fullgraph=True,
                    dynamic=False,
                )
            # Warmup static bucket shape on the capture stream before graph capture.
            in_dtype = self.amp_dtype if self.amp_dtype is not None else torch.float32
            with torch.amp.autocast(
                "cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None
            ):
                v = (static_image.to(dtype=in_dtype) * (1.0 / 255.0)).permute(0, 3, 1, 2)
                v = v.contiguous(memory_format=torch.channels_last)
                out = self._compiled_enc_fn(v)
            out.sum().backward()
            torch._foreach_zero_(self._static_grad_tensors)
            return self._compiled_enc_fn
        except Exception as exc:
            LOGGER.warning("Static compiled CNN unavailable; using eager NHWC: %s", exc)
            self._cnn_compile_failed = True
            self._compiled_enc_fn = None
            return None

    def _capture(
        self, width: int, image_dtype: torch.dtype, device: torch.device
    ) -> _CapturedBucket:
        self._ensure_initialized(device)
        self._bind_static_grads()

        static_image = torch.zeros(
            (self.batch_size, width, self.line_height, 1), dtype=image_dtype, device=device
        )
        static_lengths = torch.full((self.batch_size,), width, dtype=torch.long, device=device)

        # Save BatchNorm running stats so warmup + capture don't advance them artificially.
        bn_snapshots: list[tuple[nn.BatchNorm2d, Tensor | None, Tensor | None, Tensor | None]] = []
        for module in self.model.modules():
            if isinstance(module, nn.BatchNorm2d):
                bn_snapshots.append(
                    (
                        module,
                        module.running_mean.detach().clone()
                        if module.running_mean is not None
                        else None,
                        module.running_var.detach().clone()
                        if module.running_var is not None
                        else None,
                        module.num_batches_tracked.detach().clone()
                        if module.num_batches_tracked is not None
                        else None,
                    )
                )

        was_training = self.model.training
        self.model.train()

        # Warmup and capture on the same dedicated stream to avoid AccumulateGrad stream warnings.
        cur_stream = torch.cuda.current_stream(device)
        self._capture_stream.wait_stream(cur_stream)
        with torch.cuda.stream(self._capture_stream):
            enc_fn = self._maybe_compile_cnn(static_image)
            for _ in range(3):
                torch._foreach_zero_(self._static_grad_tensors)
                warm_logits, _ = self.model.forward_graphable(
                    static_image,
                    static_lengths,
                    amp_dtype=self.amp_dtype,
                    use_persistent_bilstm=self.use_persistent_bilstm,
                    encoder_fn=enc_fn,
                )
                warm_logits.sum().backward()
                del warm_logits
            torch._foreach_zero_(self._static_grad_tensors)

            fwd_graph = torch.cuda.CUDAGraph()
            bwd_graph = torch.cuda.CUDAGraph()

            with torch.cuda.graph(fwd_graph, pool=self._pool, stream=self._capture_stream):
                static_logits, static_out_len = self.model.forward_graphable(
                    static_image,
                    static_lengths,
                    amp_dtype=self.amp_dtype,
                    use_persistent_bilstm=self.use_persistent_bilstm,
                    encoder_fn=enc_fn,
                )

            static_grad_logits = torch.zeros_like(static_logits)
            with torch.cuda.graph(bwd_graph, pool=self._pool, stream=self._capture_stream):
                torch._foreach_zero_(self._static_grad_tensors)
                static_logits.backward(static_grad_logits)

        cur_stream.wait_stream(self._capture_stream)
        torch.cuda.synchronize(device)

        # Restore exact pre-capture BatchNorm running statistics and zero grads.
        with torch.no_grad():
            for module, mean, var, tracked in bn_snapshots:
                if mean is not None and module.running_mean is not None:
                    module.running_mean.copy_(mean)
                if var is not None and module.running_var is not None:
                    module.running_var.copy_(var)
                if tracked is not None and module.num_batches_tracked is not None:
                    module.num_batches_tracked.copy_(tracked)
            torch._foreach_zero_(self._static_grad_tensors)

        if not was_training:
            self.model.eval()

        t_steps = int(static_logits.shape[0])
        entry = _CapturedBucket(
            width=width,
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
            static_image=static_image,
            static_lengths=static_lengths,
            static_logits=static_logits,
            static_out_len=static_out_len,
            static_grad_logits=static_grad_logits,
            t_idx=torch.arange(t_steps, device=device, dtype=torch.long).unsqueeze(1),
        )
        self._buckets[width] = entry
        return entry

    def _compute_ctc_loss_and_grad(
        self,
        entry: _CapturedBucket,
        loss_fn: nn.CTCLoss,
        *,
        targets_cpu: Tensor | None,
        out_len_cpu: Tensor | None,
        target_lengths_cpu: Tensor | None,
        targets_gpu: Tensor | None,
        target_lengths_gpu: Tensor | None,
        grad_scale_tensor: Tensor | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> Tensor:
        """Compute CTC loss + d(loss)/d(logits) into ``entry.static_grad_logits``.

        Uses fused ``torch._cudnn_ctc_loss`` directly on raw logits (3.5x-4.2x faster,
        `<1e-6` exact parity with ``nn.CTCLoss(blank=0, zero_infinity=True)``) whenever
        CPU ``int32`` targets/lengths are provided and all batch items satisfy
        ``0 < tgt_len <= in_len``. Falls back cleanly to ``loss_fn`` otherwise.
        """
        use_cudnn = (
            targets_cpu is not None
            and out_len_cpu is not None
            and target_lengths_cpu is not None
            and targets_cpu.device.type == "cpu"
            and out_len_cpu.device.type == "cpu"
            and target_lengths_cpu.device.type == "cpu"
            and targets_cpu.numel() > 0
            and int(target_lengths_cpu.min()) > 0
            and bool((target_lengths_cpu <= out_len_cpu).all())
        )
        if use_cudnn:
            assert (
                targets_cpu is not None
                and out_len_cpu is not None
                and target_lengths_cpu is not None
                and self._tgt_lens_gpu_buf is not None
            )
            tgt_i32 = targets_cpu.to(dtype=torch.int32)
            in_l_i32 = out_len_cpu.to(dtype=torch.int32)
            tgt_l_i32 = target_lengths_cpu.to(dtype=torch.int32)
            if target_lengths_gpu is not None:
                denom = target_lengths_gpu.to(dtype=torch.float32).clamp(min=1.0)
            else:
                self._tgt_lens_gpu_buf.copy_(
                    target_lengths_cpu.to(dtype=torch.float32), non_blocking=True
                )
                denom = self._tgt_lens_gpu_buf.clamp(min=1.0)

            per_loss, grad_raw = torch._cudnn_ctc_loss(
                entry.static_logits, tgt_i32, in_l_i32, tgt_l_i32, 0, True, True
            )
            eff_grad_scale = grad_scale_tensor
            if eff_grad_scale is None and grad_scaler is not None:
                eff_grad_scale = grad_scaler._scale  # type: ignore[attr-defined]
            if self._loss_scalar_buf is not None and launch_ctc_postprocess(
                per_loss,
                grad_raw,
                entry.static_out_len,
                denom,
                eff_grad_scale,
                self._loss_scalar_buf,
                entry.static_grad_logits,
            ):
                return self._loss_scalar_buf

            finite = torch.isfinite(per_loss)
            batch_size = float(entry.static_logits.shape[1])
            scale = torch.where(finite, 1.0 / (denom * batch_size), torch.zeros_like(denom))
            loss = (torch.where(finite, per_loss, torch.zeros_like(per_loss)) * scale).sum()
            grad_scale_vec = scale * eff_grad_scale if eff_grad_scale is not None else scale
            valid_mask = (entry.t_idx < entry.static_out_len.unsqueeze(0)) & finite.unsqueeze(0)
            torch.where(
                valid_mask.unsqueeze(-1),
                grad_raw * grad_scale_vec.view(1, -1, 1),
                torch.zeros((), device=entry.static_logits.device, dtype=torch.float32),
                out=entry.static_grad_logits,
            )
            return loss.detach()

        # Fallback: native ATen CTCLoss on GPU.
        device = entry.static_logits.device
        t_gpu = (
            targets_gpu.to(dtype=torch.long)
            if targets_gpu is not None
            else targets_cpu.to(device=device, dtype=torch.long, non_blocking=True)  # type: ignore[union-attr]
        )
        tl_gpu = (
            target_lengths_gpu.to(dtype=torch.long)
            if target_lengths_gpu is not None
            else target_lengths_cpu.to(device=device, dtype=torch.long, non_blocking=True)  # type: ignore[union-attr]
        )
        logits_leaf = entry.static_logits.detach().requires_grad_(True)
        loss = loss_fn(logits_leaf.log_softmax(-1), t_gpu, entry.static_out_len, tl_gpu)
        if grad_scale_tensor is not None:
            loss_for_grad = loss * grad_scale_tensor
        elif grad_scaler is not None:
            loss_for_grad = grad_scaler.scale(loss)
        else:
            loss_for_grad = loss
        (grad_logits,) = torch.autograd.grad(loss_for_grad, (logits_leaf,))
        entry.static_grad_logits.copy_(grad_logits)
        return loss.detach()

    def forward_and_backward(
        self,
        image: Tensor,
        image_lengths: Tensor,
        loss_fn: nn.CTCLoss,
        targets: Tensor,
        target_lengths: Tensor,
        *,
        grad_scaler: torch.amp.GradScaler | None = None,
        targets_cpu: Tensor | None = None,
        out_len_cpu: Tensor | None = None,
        target_lengths_cpu: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run bucketed graph forward -> CTC loss -> graph backward.

        Returns ``(unscaled_loss, logits_tbc, out_len)`` and populates ``p.grad``
        on every trainable parameter in ``self.model``.
        """
        raw_width = int(image.shape[1])
        width = bucket_width(raw_width)
        entry = self._buckets.get(width)
        if entry is None:
            entry = self._capture(width, image.dtype, image.device)

        if raw_width == width:
            entry.static_image.copy_(image, non_blocking=True)
        else:
            entry.static_image[:, :raw_width].copy_(image, non_blocking=True)
            entry.static_image[:, raw_width:].zero_()
        entry.static_lengths.copy_(image_lengths, non_blocking=True)

        entry.fwd_graph.replay()

        loss = self._compute_ctc_loss_and_grad(
            entry,
            loss_fn,
            targets_cpu=targets_cpu,
            out_len_cpu=out_len_cpu,
            target_lengths_cpu=target_lengths_cpu,
            targets_gpu=targets,
            target_lengths_gpu=target_lengths,
            grad_scaler=grad_scaler,
        )

        self._bind_static_grads()
        entry.bwd_graph.replay()
        return loss, entry.static_logits, entry.static_out_len

    def setup_opt_ema_graph(
        self,
        optimizer: torch.optim.Optimizer,
        ema: Any,
        *,
        max_grad_norm: float,
        use_grad_scaler: bool,
        device: torch.device,
    ) -> None:
        """Capture unscale + clip_grad_norm + AdamW(fused, capturable) + EMA + scale update."""
        self._ensure_initialized(device)
        self._bind_static_grads()
        assert self._static_grads is not None

        # Ensure EMA caches are initialized on the target device with matching memory formats.
        if next(ema.model.parameters()).device != device:
            ema.model.to(device)
        if hasattr(ema.model, "to_channels_last_encoder"):
            ema.model.to_channels_last_encoder()
        ema._rebuild_cache(self.model, device)

        # Convert optimizer param_group LRs to 0-d GPU tensors for zero-sync updates.
        self._lr_gpu_tensors = []
        saved_lrs: list[float] = []
        for group in optimizer.param_groups:
            lr_val = float(group["lr"])
            saved_lrs.append(lr_val)
            lr_gpu = torch.tensor(lr_val, device=device, dtype=torch.float32)
            group["lr"] = lr_gpu
            group["capturable"] = True
            self._lr_gpu_tensors.append(lr_gpu)

        # Materialize AdamW state buffers (exp_avg, exp_avg_sq, step) before capture
        # without changing parameter values (zero grads + zero lr during dummy init).
        saved_wds = [float(g.get("weight_decay", 0.0)) for g in optimizer.param_groups]
        with torch.no_grad():
            for g, lr_gpu in zip(optimizer.param_groups, self._lr_gpu_tensors, strict=True):
                lr_gpu.zero_()
                g["weight_decay"] = 0.0
            torch._foreach_zero_(self._static_grad_tensors)
            optimizer.step()
            # Reset step counters to 0 so the first real training step is step=1.
            for state in optimizer.state.values():
                if (
                    isinstance(state, dict)
                    and "step" in state
                    and isinstance(state["step"], Tensor)
                ):
                    state["step"].zero_()
            for g, lr_gpu, lr_v, wd_v in zip(
                optimizer.param_groups, self._lr_gpu_tensors, saved_lrs, saved_wds, strict=True
            ):
                lr_gpu.fill_(lr_v)
                g["weight_decay"] = wd_v

        # Save exact initial model + EMA + optimizer states so graph capture warmup is lossless.
        param_snap = [p.detach().clone() for p, _ in self._static_grads]
        ema_snap = [t.detach().clone() for t in ema._float_targets]
        opt_state_snap = {
            k: {sk: sv.detach().clone() if isinstance(sv, Tensor) else sv for sk, sv in v.items()}
            for k, v in optimizer.state.items()
        }

        self._static_grad_norm = torch.zeros((), device=device, dtype=torch.float32)
        self._norm_sq_buf = torch.zeros((), device=device, dtype=torch.float32)
        if use_grad_scaler:
            self._grad_scale_tensor = torch.tensor(65536.0, device=device, dtype=torch.float32)
            self._growth_tracker_tensor = torch.tensor(0, device=device, dtype=torch.int32)
            self._found_inf_tensor = torch.tensor(0.0, device=device, dtype=torch.float32)
            self._inv_scale_tensor = torch.empty((), device=device, dtype=torch.float32)
            one_t = torch.tensor(1.0, device=device, dtype=torch.float32)
            zero_t = torch.tensor(0.0, device=device, dtype=torch.float32)
            ema_alpha_val = torch.tensor(1.0 - float(ema.decay), device=device, dtype=torch.float32)
            ema_alpha_buf = torch.empty((), device=device, dtype=torch.float32)
            ema_keep_buf = torch.empty((), device=device, dtype=torch.float32)
            self._opt_ema_keepalive = [one_t, zero_t, ema_alpha_val, ema_alpha_buf, ema_keep_buf]
            optimizer.found_inf = self._found_inf_tensor  # type: ignore[attr-defined]
            optimizer.grad_scale = None  # type: ignore[attr-defined]
        else:
            self._grad_scale_tensor = None
            self._growth_tracker_tensor = None
            self._found_inf_tensor = None
            self._inv_scale_tensor = None
            one_t = zero_t = ema_alpha_val = ema_alpha_buf = ema_keep_buf = None
            self._opt_ema_keepalive = []

        grad_norm_buf = self._static_grad_norm
        static_grads = self._static_grad_tensors
        ema_float_targets = ema._float_targets
        ema_float_sources = ema._float_sources
        ema_nonfloat_pairs = ema._nonfloat_pairs
        ema_one_minus_decay = 1.0 - float(ema.decay)

        # Prebuild GPU pointer table for single-kernel fused conditional fp32 EMA update.
        def _same_dense_layout(t: Tensor, s: Tensor) -> bool:
            if t.dtype != torch.float32 or s.dtype != torch.float32 or t.stride() != s.stride():
                return False
            if t.is_contiguous():
                return True
            return t.ndim == 4 and t.is_contiguous(memory_format=torch.channels_last)

        self._ema_meta = None
        if ema_float_targets and all(
            _same_dense_layout(t, s)
            for t, s in zip(ema_float_targets, ema_float_sources, strict=True)
        ):
            offsets = [0]
            for t in ema_float_targets:
                offsets.append(offsets[-1] + int(t.numel()))
            t_ptrs = torch.tensor(
                [t.data_ptr() for t in ema_float_targets], device=device, dtype=torch.uint64
            )
            s_ptrs = torch.tensor(
                [s.data_ptr() for s in ema_float_sources], device=device, dtype=torch.uint64
            )
            off_t = torch.tensor(offsets, device=device, dtype=torch.int64)
            self._ema_meta = (t_ptrs, s_ptrs, off_t, len(ema_float_targets), offsets[-1])

        self._grad_clip_meta = None
        if static_grads and all(
            g.dtype == torch.float32
            and (
                g.is_contiguous()
                or (g.ndim == 4 and g.is_contiguous(memory_format=torch.channels_last))
            )
            for g in static_grads
        ):
            g_offsets = [0]
            for g in static_grads:
                g_offsets.append(g_offsets[-1] + int(g.numel()))
            g_ptrs = torch.tensor(
                [g.data_ptr() for g in static_grads], device=device, dtype=torch.uint64
            )
            g_off_t = torch.tensor(g_offsets, device=device, dtype=torch.int64)
            self._grad_clip_meta = (g_ptrs, g_off_t, len(static_grads), g_offsets[-1])

        ema_meta = self._ema_meta
        grad_clip_meta = self._grad_clip_meta
        norm_sq_buf = self._norm_sq_buf

        def _post_bwd_body() -> None:
            if use_grad_scaler:
                assert (
                    self._found_inf_tensor is not None
                    and self._grad_scale_tensor is not None
                    and self._inv_scale_tensor is not None
                )
                self._found_inf_tensor.zero_()
                torch.reciprocal(self._grad_scale_tensor, out=self._inv_scale_tensor)
                torch._amp_foreach_non_finite_check_and_unscale_(
                    static_grads, self._found_inf_tensor, self._inv_scale_tensor
                )
            if max_grad_norm > 0.0:
                used_fused_clip = False
                if grad_clip_meta is not None and norm_sq_buf is not None:
                    g_ptrs, g_off_t, n_g, tot_g = grad_clip_meta
                    used_fused_clip = launch_fused_grad_clip(
                        g_ptrs, g_off_t, n_g, tot_g, norm_sq_buf, grad_norm_buf, max_grad_norm
                    )
                if not used_fused_clip:
                    norms = torch._foreach_norm(static_grads, 2.0)
                    total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.0)
                    grad_norm_buf.copy_(total_norm)
                    clip_coef = (max_grad_norm / (total_norm + 1e-6)).clamp_(max=1.0)
                    torch._foreach_mul_(static_grads, clip_coef)
            optimizer.step()
            if ema_float_targets:
                used_fused_ema = False
                if ema_meta is not None:
                    t_ptrs, s_ptrs, off_t, n_t, tot_n = ema_meta
                    used_fused_ema = launch_fused_conditional_ema(
                        t_ptrs,
                        s_ptrs,
                        off_t,
                        n_t,
                        tot_n,
                        self._found_inf_tensor if use_grad_scaler else None,
                        ema_one_minus_decay,
                    )
                if not used_fused_ema:
                    if use_grad_scaler:
                        assert (
                            self._found_inf_tensor is not None
                            and ema_alpha_val is not None
                            and zero_t is not None
                            and one_t is not None
                            and ema_alpha_buf is not None
                            and ema_keep_buf is not None
                        )
                        torch.where(
                            self._found_inf_tensor == 0.0, ema_alpha_val, zero_t, out=ema_alpha_buf
                        )
                        torch.sub(one_t, ema_alpha_buf, out=ema_keep_buf)
                        torch._foreach_mul_(ema_float_targets, ema_keep_buf)
                        scaled_src = torch._foreach_mul(ema_float_sources, ema_alpha_buf)
                        torch._foreach_add_(ema_float_targets, scaled_src)
                    else:
                        torch._foreach_lerp_(
                            ema_float_targets, ema_float_sources, ema_one_minus_decay
                        )
            for tgt, src in ema_nonfloat_pairs:
                tgt.copy_(src)
            if use_grad_scaler:
                assert (
                    self._grad_scale_tensor is not None
                    and self._growth_tracker_tensor is not None
                    and self._found_inf_tensor is not None
                )
                torch._amp_update_scale_(
                    self._grad_scale_tensor,
                    self._growth_tracker_tensor,
                    self._found_inf_tensor,
                    2.0,
                    0.5,
                    2000,
                )

        cur_stream = torch.cuda.current_stream(device)
        self._capture_stream.wait_stream(cur_stream)
        with torch.cuda.stream(self._capture_stream):
            for _ in range(2):
                _post_bwd_body()
            opt_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(opt_graph, pool=self._pool, stream=self._capture_stream):
                _post_bwd_body()
        cur_stream.wait_stream(self._capture_stream)
        torch.cuda.synchronize(device)

        # Restore exact pre-capture weights, EMA, optimizer states, and scaler.
        with torch.no_grad():
            for (p, _), orig in zip(self._static_grads, param_snap, strict=True):
                p.copy_(orig)
            for t, orig in zip(ema_float_targets, ema_snap, strict=True):
                t.copy_(orig)
            for k, orig_dict in opt_state_snap.items():
                cur_dict = optimizer.state[k]
                for sk, orig_v in orig_dict.items():
                    if isinstance(orig_v, Tensor):
                        cur_dict[sk].copy_(orig_v)
            if self._grad_scale_tensor is not None:
                self._grad_scale_tensor.fill_(65536.0)
            if self._growth_tracker_tensor is not None:
                self._growth_tracker_tensor.zero_()
            if self._found_inf_tensor is not None:
                self._found_inf_tensor.zero_()
            torch._foreach_zero_(self._static_grad_tensors)

        self._opt_ema_graph = opt_graph

    def full_training_step(
        self,
        image_gpu: Tensor,
        image_lengths_gpu: Tensor,
        loss_fn: nn.CTCLoss,
        *,
        targets_cpu: Tensor,
        out_len_cpu: Tensor,
        target_lengths_cpu: Tensor,
        target_lengths_gpu: Tensor | None = None,
        lrs: list[float],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Execute a complete zero-sync training step: fwd -> cuDNN CTC -> bwd -> opt+EMA."""
        assert self._opt_ema_graph is not None
        raw_width = int(image_gpu.shape[1])
        width = bucket_width(raw_width)
        entry = self._buckets.get(width)
        if entry is None:
            entry = self._capture(width, image_gpu.dtype, image_gpu.device)

        if raw_width == width:
            entry.static_image.copy_(image_gpu, non_blocking=True)
        else:
            entry.static_image[:, :raw_width].copy_(image_gpu, non_blocking=True)
            if raw_width < entry.last_raw_width:
                entry.static_image[:, raw_width : entry.last_raw_width].zero_()
        entry.last_raw_width = raw_width
        entry.static_lengths.copy_(image_lengths_gpu, non_blocking=True)

        # Async race-free LR update (scalar passed by value to fill_ kernel, zero host sync).
        for lr_val, lr_gpu in zip(lrs, self._lr_gpu_tensors, strict=True):
            lr_gpu.fill_(lr_val)

        entry.fwd_graph.replay()

        loss = self._compute_ctc_loss_and_grad(
            entry,
            loss_fn,
            targets_cpu=targets_cpu,
            out_len_cpu=out_len_cpu,
            target_lengths_cpu=target_lengths_cpu,
            targets_gpu=None,
            target_lengths_gpu=target_lengths_gpu,
            grad_scale_tensor=self._grad_scale_tensor,
        )

        entry.bwd_graph.replay()
        self._opt_ema_graph.replay()
        return loss, entry.static_logits, entry.static_out_len

    @property
    def last_grad_norm(self) -> Tensor | None:
        return self._static_grad_norm
