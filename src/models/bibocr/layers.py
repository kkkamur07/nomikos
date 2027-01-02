"""PyTorch layers used by the canonical Bibocr CNN–BiLSTM model."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from .config import BibocrTorchLayerConfig, maxpool_strides, require_int, require_tuple
from .persistent_bilstm import (
    PersistentBiLSTMWorkspace,
    can_use_persistent_bilstm,
    persistent_bilstm_forward,
)


class SameConv2d(nn.Module):
    def __init__(self, *, input_channels: int, config: BibocrTorchLayerConfig) -> None:
        super().__init__()
        self.padding = config.padding or "valid"
        self.conv = nn.Conv2d(
            input_channels,
            require_int(config.filters, config.name, "filters"),
            kernel_size=require_tuple(config.kernel_size, config.name, "kernel_size"),
            stride=require_tuple(config.strides, config.name, "strides"),
            padding=0,
        )
        self.activation = _activation(config.activation)

    def forward(self, value: Tensor) -> Tensor:
        if self.padding == "same":
            value = _pad_same(value, self.conv.kernel_size, self.conv.stride)
        elif self.padding != "valid":
            raise ValueError(f"Unsupported Conv2D padding: {self.padding}")
        value = self.conv(value)
        return self.activation(value) if self.activation is not None else value


class SameMaxPool2d(nn.Module):
    def __init__(self, config: BibocrTorchLayerConfig) -> None:
        super().__init__()
        self.pool_size = require_tuple(config.pool_size, config.name, "pool_size")
        self.strides = maxpool_strides(config)
        self.padding = config.padding or "valid"

    def forward(self, value: Tensor) -> Tensor:
        if self.padding == "same":
            value = _pad_same(value, self.pool_size, self.strides, padding_value=float("-inf"))
        elif self.padding != "valid":
            raise ValueError(f"Unsupported MaxPool2D padding: {self.padding}")
        return functional.max_pool2d(value, kernel_size=self.pool_size, stride=self.strides)


class LazyBiLSTM(nn.Module):
    """Materialize after the CNN determines the feature width."""

    def __init__(self, config: BibocrTorchLayerConfig) -> None:
        super().__init__()
        self.hidden_nodes = require_int(config.hidden_nodes, config.name, "hidden_nodes")
        if (config.merge_mode or "concat") != "concat":
            raise ValueError(f"Unsupported BiLSTM merge mode: {config.merge_mode}")
        self.lstm: nn.LSTM | None = None
        self._persistent_ws: dict[tuple[int, torch.dtype], PersistentBiLSTMWorkspace] = {}

    def flatten_direction_parameters(self) -> None:
        """Compact forward and reverse weights into separate contiguous cuDNN buffers.

        Preserves identical ``state_dict`` keys, parameter objects, and values,
        while allowing unidirectional ``_VF.lstm`` calls in ``forward_exact_unpacked``
        to run with zero cuDNN weight-compaction overhead.
        """
        if self.lstm is None:
            return
        lstm = self.lstm
        if not lstm.weight_ih_l0.is_cuda:
            return
        fwd = [lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0]
        bwd = [
            lstm.weight_ih_l0_reverse,
            lstm.weight_hh_l0_reverse,
            lstm.bias_ih_l0_reverse,
            lstm.bias_hh_l0_reverse,
        ]
        with torch.no_grad():
            torch._cudnn_rnn_flatten_weight(
                fwd, 4, lstm.input_size, 2, lstm.hidden_size, 0, 1, True, False
            )
            torch._cudnn_rnn_flatten_weight(
                bwd, 4, lstm.input_size, 2, lstm.hidden_size, 0, 1, True, False
            )

    def forward_persistent(
        self,
        value_tb: Tensor,
        output_lengths: Tensor,
    ) -> Tensor | None:
        """Run our NVRTC persistent TensorCore BiLSTM if supported, else return ``None``."""
        assert self.lstm is not None
        lstm = self.lstm
        if not can_use_persistent_bilstm(value_tb, lstm.hidden_size):
            return None
        key = (int(value_tb.device.index or 0), value_tb.dtype)
        ws = self._persistent_ws.get(key)
        if ws is None:
            ws = PersistentBiLSTMWorkspace(value_tb.device, value_tb.dtype, lstm.hidden_size)
            self._persistent_ws[key] = ws
        return persistent_bilstm_forward(
            value_tb,
            output_lengths,
            lstm.weight_ih_l0,
            lstm.weight_hh_l0,
            lstm.bias_ih_l0,
            lstm.bias_hh_l0,
            lstm.weight_ih_l0_reverse,
            lstm.weight_hh_l0_reverse,
            lstm.bias_ih_l0_reverse,
            lstm.bias_hh_l0_reverse,
            ws,
            training=lstm.training,
        )

    def forward_exact_unpacked(
        self,
        value_tb: Tensor,
        rev_idx: Tensor,
        valid_tb: Tensor,
    ) -> Tensor:
        """CUDA-graph-capturable BiLSTM mathematically identical to ``pack_padded_sequence``.

        ``value_tb`` has shape ``(T, B, D)``, ``rev_idx`` has shape ``(T, B)``
        mapping ``t -> clamp(L[b] - 1 - t, min=0)``, and ``valid_tb`` is a
        ``(T, B, 1)`` boolean mask for ``t < L[b]``.

        Forward runs unpacked on ``value_tb`` (right padding never affects
        ``t < L[b]``). Reverse gathers valid frames in reversed order to the
        left so the reverse direction starts at ``t = L[b] - 1`` with zero
        state, runs unpacked, gathers back, and masks invalid positions to 0.
        Both forward activations and backward parameter gradients match
        ``pack_padded_sequence`` identically without host syncs.
        """
        assert self.lstm is not None
        lstm = self.lstm
        _, batch_size, feat_dim = value_tb.shape
        h0 = value_tb.new_zeros((1, batch_size, lstm.hidden_size))
        c0 = value_tb.new_zeros((1, batch_size, lstm.hidden_size))
        fwd_params = (lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0)
        bwd_params = (
            lstm.weight_ih_l0_reverse,
            lstm.weight_hh_l0_reverse,
            lstm.bias_ih_l0_reverse,
            lstm.bias_hh_l0_reverse,
        )
        x_rev = torch.gather(value_tb, 0, rev_idx.unsqueeze(-1).expand(-1, -1, feat_dim))
        y_fwd, _, _ = torch._VF.lstm(
            value_tb, (h0, c0), fwd_params, True, 1, 0.0, lstm.training, False, False
        )
        y_rev, _, _ = torch._VF.lstm(
            x_rev, (h0, c0), bwd_params, True, 1, 0.0, lstm.training, False, False
        )
        y_bwd = torch.gather(y_rev, 0, rev_idx.unsqueeze(-1).expand(-1, -1, lstm.hidden_size))
        return torch.cat([y_fwd, y_bwd], dim=-1) * valid_tb

    def forward(
        self,
        value: Tensor,
        sequence_lengths: Tensor | None = None,
        *,
        sequence_lengths_cpu: Tensor | None = None,
    ) -> Tensor:
        if self.lstm is None:
            self.lstm = nn.LSTM(
                input_size=value.shape[-1],
                hidden_size=self.hidden_nodes,
                batch_first=True,
                bidirectional=True,
            ).to(device=value.device, dtype=value.dtype)
        # cuDNN does not support bfloat16 for packed nn.LSTM; running LSTM inside
        # bf16 autocast silently falls back to an unfused sequential loop (~4x slower).
        # Exit autocast to fp32 (TF32 on Ampere+) only under CUDA bfloat16 autocast.
        if (
            value.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            with torch.amp.autocast("cuda", enabled=False):
                return self._run_lstm(
                    value.float(), sequence_lengths, sequence_lengths_cpu=sequence_lengths_cpu
                )
        return self._run_lstm(value, sequence_lengths, sequence_lengths_cpu=sequence_lengths_cpu)

    def _run_lstm(
        self,
        value: Tensor,
        sequence_lengths: Tensor | None,
        *,
        sequence_lengths_cpu: Tensor | None = None,
    ) -> Tensor:
        assert self.lstm is not None
        if sequence_lengths is None and sequence_lengths_cpu is None:
            return self.lstm(value)[0]
        lengths_cpu = (
            sequence_lengths_cpu
            if sequence_lengths_cpu is not None
            else sequence_lengths.detach().to(device="cpu", dtype=torch.long)  # type: ignore[union-attr]
        )
        if lengths_cpu.ndim != 1 or lengths_cpu.shape[0] != value.shape[0]:
            raise ValueError(
                "BiLSTM sequence lengths must contain one positive length per batch item."
            )
        if bool((lengths_cpu <= 0).any()) or bool((lengths_cpu > value.shape[1]).any()):
            raise ValueError(
                "BiLSTM sequence lengths must be positive and no greater than the time dimension."
            )
        packed = nn.utils.rnn.pack_padded_sequence(
            value,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=value.shape[1],
        )
        return output


def cnn_to_sequence(value: Tensor) -> Tensor:
    batch, channels, time, height = value.shape
    return value.permute(0, 2, 3, 1).reshape(batch, time, height * channels)


def _pad_same(
    inputs: Tensor,
    kernel_size: tuple[int, int],
    strides: tuple[int, int],
    *,
    padding_value: float = 0.0,
) -> Tensor:
    pad_time = _same_padding_amount(inputs.shape[-2], kernel_size[0], strides[0])
    pad_height = _same_padding_amount(inputs.shape[-1], kernel_size[1], strides[1])
    return functional.pad(
        inputs,
        (pad_height // 2, pad_height - pad_height // 2, pad_time // 2, pad_time - pad_time // 2),
        value=padding_value,
    )


def _same_padding_amount(size: int, kernel: int, stride: int) -> int:
    return max((math.ceil(size / stride) - 1) * stride + kernel - size, 0)


def _activation(name: str | None) -> nn.Module | None:
    if name is None:
        return None
    activations: dict[str, nn.Module] = {
        "relu": nn.ReLU(),
        "sigmoid": nn.Sigmoid(),
        "tanh": nn.Tanh(),
        "leaky_relu": nn.LeakyReLU(negative_slope=0.1),
    }
    try:
        return activations[name]
    except KeyError as error:
        raise ValueError(f"Unsupported activation: {name}") from error
