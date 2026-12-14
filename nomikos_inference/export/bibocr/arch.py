"""ResNet-encoder BibOCR PyTorch models (export-time only).

Mirrors ``src/models/bibocr/arch.py`` without pulling in the training stack
(``transformers``, ``hydra``, etc.) so ``nomikos_inference/export/bibocr`` works
under ``uv run --group export``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from nomikos_inference.export.calamari.config import CalamariTorchConfig
from nomikos_inference.export.calamari.model import CalamariTorchModel


class BasicBlock(nn.Module):
    """ResNet v1 basic block: relu(BN(conv(relu(BN(conv(x))))) + skip(x))."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride == 1 and in_channels == out_channels:
            self.skip: nn.Module = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, value: Tensor) -> Tensor:
        out = self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(value)))))
        return torch.relu(out + self.skip(value))


class _StemStage1(nn.Module):
    """Stem conv (named ``conv`` for the checkpoint sniffer) + stage-1 block."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, width, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(width)
        self.block = BasicBlock(width, width, stride=1)

    def forward(self, value: Tensor) -> Tensor:
        return self.block(torch.relu(self.bn(self.conv(value))))


class _Stage3Adapter(nn.Module):
    """Stage-3 block + 1x1 adapter (named ``conv`` for the checkpoint sniffer)."""

    def __init__(self, in_channels: int, mid_channels: int, out_channels: int = 60) -> None:
        super().__init__()
        self.block = BasicBlock(in_channels, mid_channels, stride=2)
        self.conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, value: Tensor) -> Tensor:
        return torch.relu(self.bn(self.conv(self.block(value))))


class Resnet60Model(CalamariTorchModel):
    """CalamariTorchModel with the conv/pool stack replaced by the ResNet backbone."""

    WIDTHS: tuple[int, int, int] = (64, 128, 256)

    def __init__(self, config: CalamariTorchConfig) -> None:
        super().__init__(config)
        w0, w1, w2 = self.WIDTHS
        self.layers[0] = _StemStage1(w0)
        self.layers[1] = BasicBlock(w0, w1, stride=2)
        self.layers[2] = _Stage3Adapter(w1, w2)
        self.layers[3] = nn.Identity()


class Resnet60SlimModel(Resnet60Model):
    """Same layout at slim widths (40/60/80, 2.68M params)."""

    WIDTHS = (40, 60, 80)


DEFAULT_ARCH = "slim"
MODELS: dict[str, type[Resnet60Model]] = {
    "slim": Resnet60SlimModel,
    "base": Resnet60Model,
    "resnet60_slim": Resnet60SlimModel,
    "resnet60": Resnet60Model,
}

__all__ = [
    "DEFAULT_ARCH",
    "MODELS",
    "BasicBlock",
    "Resnet60Model",
    "Resnet60SlimModel",
]
