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

    def forward(self, image: Tensor, image_lengths: Tensor | None = None) -> dict[str, Tensor]:
        if image.ndim != 4:
            raise ValueError("Bibocr images must have shape (batch, time, height, channels).")
        value = image.to(dtype=torch.float32) / 255.0
        if image_lengths is None:
            image_lengths = torch.full(
                (value.shape[0],), value.shape[1], dtype=torch.long, device=value.device
            )
        output_lengths = self.config.downscaled_sequence_lengths(image_lengths)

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
                    value = cnn_to_sequence(value)
                value = layer(value, output_lengths)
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
