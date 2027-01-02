"""Bibocr-compatible CNN–BiLSTM recognizer implemented in PyTorch."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn

from .config import BibocrTorchConfig, require_int
from .layers import LazyBiLSTM, SameConv2d, SameMaxPool2d, cnn_to_sequence


class BibocrTorchModel(nn.Module):
    """Recognize NHWC grayscale line images with CTC logits."""

    def __init__(self, config: BibocrTorchConfig) -> None:
        super().__init__()
        if config.classes < 2:
            raise ValueError("Bibocr requires at least blank and one character class.")
        self.config = config
        self.layers = nn.ModuleList()
        channels = 1
        for layer_config in config.layers:
            if layer_config.kind == "conv2d":
                layer = SameConv2d(input_channels=channels, config=layer_config)
                channels = require_int(layer_config.filters, layer_config.name, "filters")
            elif layer_config.kind == "maxpool2d":
                layer = SameMaxPool2d(layer_config)
            elif layer_config.kind == "bilstm":
                layer = LazyBiLSTM(layer_config)
            elif layer_config.kind == "dropout":
                layer = nn.Dropout(p=float(layer_config.rate or 0.0))
            else:
                raise ValueError(f"Unsupported Bibocr layer kind: {layer_config.kind}")
            self.layers.append(layer)
        self.logits = nn.LazyLinear(config.classes)
        self._encoder_layer_count = next(
            (i for i, layer in enumerate(self.layers) if isinstance(layer, LazyBiLSTM)),
            len(self.layers),
        )
        self._compiled_encoder: Callable[[Tensor], Tensor] | None = None
        self._bilstm_directions_flattened = False
        self._encoder_channels_last = False

    def _encoder_forward(self, value: Tensor) -> Tensor:
        for index in range(self._encoder_layer_count):
            value = self.layers[index](value)
        return value

    def compile_encoder(self) -> None:
        """Compile only the CNN encoder with dynamic width and zero state-dict changes.

        Skips ``LazyBiLSTM`` (whose ``nn.LSTM`` / ``pack_padded_sequence`` causes
        Dynamo graph breaks ``gb0014``/``gb7000``) and enables Inductor
        ``force_layout_optimization`` so ``convolution_backward_lowering`` takes
        its channels-last path instead of calling ``guard_int_seq`` on symbolic
        widths (which otherwise specializes every unique batch width and triggers
        a full recompile per step).
        """
        if self._encoder_layer_count == 0 or self._compiled_encoder is not None:
            return
        if hasattr(torch, "_inductor") and hasattr(torch._inductor, "config"):
            torch._inductor.config.layout_optimization = True
            torch._inductor.config.force_layout_optimization = True
        self._compiled_encoder = torch.compile(self._encoder_forward, dynamic=True)

    def to_channels_last_encoder(self) -> None:
        """Convert CNN encoder parameters/buffers to NHWC channels_last in-place."""
        if self._encoder_channels_last:
            return
        for index in range(self._encoder_layer_count):
            self.layers[index].to(memory_format=torch.channels_last)
        self._encoder_channels_last = True

    def flatten_bilstm_directions(self) -> None:
        """Compact each LazyBiLSTM's forward and reverse weights for CUDA Graph execution."""
        for layer in self.layers:
            if isinstance(layer, LazyBiLSTM):
                layer.flatten_direction_parameters()
        self._bilstm_directions_flattened = True

    def forward_graphable(
        self,
        image: Tensor,
        image_lengths: Tensor,
        *,
        amp_dtype: torch.dtype | None = None,
        use_persistent_bilstm: bool = True,
        encoder_fn: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Zero-sync CUDA-graph-capturable forward returning ``(logits_tbc_fp32, out_len)``.

        Produces outputs and backward gradients mathematically identical to
        ``forward()`` (using exact-packed-equivalent bidirectional LSTM), while
        eliminating host-device syncs and returning time-major ``(T, B, C)``
        float32 logits ready for ``log_softmax(-1)`` / ``_cudnn_ctc_loss``.
        """
        use_amp = amp_dtype is not None and image.is_cuda
        enc = encoder_fn if encoder_fn is not None else self._encoder_forward
        in_dtype = amp_dtype if use_amp and amp_dtype is not None else torch.float32
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            value = (image.to(dtype=in_dtype) * (1.0 / 255.0)).permute(0, 3, 1, 2)
            if self._encoder_channels_last:
                value = value.contiguous(memory_format=torch.channels_last)
            value = enc(value)
            batch, channels, time_steps, height = value.shape
            value = value.permute(2, 0, 3, 1).reshape(time_steps, batch, height * channels)

        output_lengths = self.config.downscaled_sequence_lengths(image_lengths)

        # Fast path: persistent TensorCore BiLSTM supports both fp16 and bf16 natively!
        if use_amp and use_persistent_bilstm and amp_dtype in (torch.float16, torch.bfloat16):
            value_amp = value.to(dtype=amp_dtype)
            first_bilstm = next(
                (
                    self.layers[i]
                    for i in range(self._encoder_layer_count, len(self.layers))
                    if isinstance(self.layers[i], LazyBiLSTM)
                ),
                None,
            )
            if first_bilstm is not None and first_bilstm.lstm is not None:
                from .persistent_bilstm import can_use_persistent_bilstm

                if can_use_persistent_bilstm(value_amp, first_bilstm.lstm.hidden_size):
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        cur = value_amp
                        for index in range(self._encoder_layer_count, len(self.layers)):
                            layer = self.layers[index]
                            if isinstance(layer, LazyBiLSTM):
                                out_p = layer.forward_persistent(cur, output_lengths)
                                assert out_p is not None
                                cur = out_p
                            else:
                                cur = layer(cur)
                        blank_last_logits = self.logits(cur)
                        logits = torch.roll(blank_last_logits, shifts=1, dims=-1)
                    logits = logits.float()
                    if self.config.temperature > 0:
                        logits = logits / self.config.temperature
                    return logits, output_lengths

        t_idx = torch.arange(time_steps, device=value.device).unsqueeze(1)
        valid_tb = (t_idx < output_lengths.unsqueeze(0)).unsqueeze(-1)
        rev_idx = (output_lengths.unsqueeze(0) - 1 - t_idx).clamp_(min=0)

        # Fallback: cuDNN unpacked exact-packed-equiv BiLSTM.
        # cuDNN does not support bf16 RNN well, so under bf16 autocast run in fp32 (TF32);
        # under fp16 autocast run in fp16.
        if use_amp and amp_dtype == torch.float16:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                for index in range(self._encoder_layer_count, len(self.layers)):
                    layer = self.layers[index]
                    if isinstance(layer, LazyBiLSTM):
                        value = layer.forward_exact_unpacked(value, rev_idx, valid_tb)
                    else:
                        value = layer(value)
                blank_last_logits = self.logits(value)
                logits = torch.roll(blank_last_logits, shifts=1, dims=-1)
        else:
            value = value.float()
            for index in range(self._encoder_layer_count, len(self.layers)):
                layer = self.layers[index]
                if isinstance(layer, LazyBiLSTM):
                    value = layer.forward_exact_unpacked(value, rev_idx, valid_tb)
                else:
                    value = layer(value)
            blank_last_logits = self.logits(value)
            logits = torch.roll(blank_last_logits, shifts=1, dims=-1)

        logits = logits.float()
        if self.config.temperature > 0:
            logits = logits / self.config.temperature
        return logits, output_lengths

    def forward(self, image: Tensor, image_lengths: Tensor | None = None) -> dict[str, Tensor]:
        if image.ndim != 4:
            raise ValueError("Bibocr images must have shape (batch, time, height, channels).")
        value = image.to(dtype=torch.float32) / 255.0
        if image_lengths is None:
            image_lengths = torch.full(
                (value.shape[0],), value.shape[1], dtype=torch.long, device=value.device
            )
        output_lengths = self.config.downscaled_sequence_lengths(image_lengths)
        # Move lengths to CPU at most once across all BiLSTM layers (avoids 6x syncs/step).
        output_lengths_cpu: Tensor | None = None

        value = value.permute(0, 3, 1, 2)
        if self._compiled_encoder is not None and self.training and self._encoder_layer_count > 0:
            if value.shape[2] >= 2:
                torch._dynamo.mark_dynamic(value, 2)
            value = self._compiled_encoder(value)
            start_index = self._encoder_layer_count
        else:
            start_index = 0
        for index in range(start_index, len(self.layers)):
            layer = self.layers[index]
            if isinstance(layer, LazyBiLSTM):
                if value.ndim == 4:
                    if (
                        self._bilstm_directions_flattened
                        and value.is_cuda
                        and layer.lstm is not None
                    ):
                        batch, channels, time_steps, height = value.shape
                        value = value.permute(2, 0, 3, 1).reshape(
                            time_steps, batch, height * channels
                        )
                        t_idx = torch.arange(time_steps, device=value.device).unsqueeze(1)
                        valid_tb = (t_idx < output_lengths.unsqueeze(0)).unsqueeze(-1)
                        rev_idx = (output_lengths.unsqueeze(0) - 1 - t_idx).clamp_(min=0)
                        if (
                            torch.is_autocast_enabled("cuda")
                            and torch.get_autocast_dtype("cuda") == torch.bfloat16
                        ):
                            with torch.amp.autocast("cuda", enabled=False):
                                value = value.float()
                                for tail_index in range(index, len(self.layers)):
                                    tail_layer = self.layers[tail_index]
                                    if isinstance(tail_layer, LazyBiLSTM):
                                        value = tail_layer.forward_exact_unpacked(
                                            value, rev_idx, valid_tb
                                        )
                                    else:
                                        value = tail_layer(value)
                        else:
                            for tail_index in range(index, len(self.layers)):
                                tail_layer = self.layers[tail_index]
                                if isinstance(tail_layer, LazyBiLSTM):
                                    value = tail_layer.forward_exact_unpacked(
                                        value, rev_idx, valid_tb
                                    )
                                else:
                                    value = tail_layer(value)
                        value = value.transpose(0, 1).contiguous()
                        break
                    value = cnn_to_sequence(value)
                if output_lengths_cpu is None:
                    output_lengths_cpu = output_lengths.detach().to(device="cpu", dtype=torch.long)
                value = layer(value, output_lengths, sequence_lengths_cpu=output_lengths_cpu)
            else:
                value = layer(value)
        if value.ndim == 4:
            value = cnn_to_sequence(value)

        blank_last_logits = self.logits(value)
        logits = torch.roll(blank_last_logits, shifts=1, dims=-1)
        if self.config.temperature > 0:
            logits = logits / self.config.temperature
        return {
            "blank_last_logits": blank_last_logits,
            "logits": logits,
            "out_len": output_lengths,
        }
