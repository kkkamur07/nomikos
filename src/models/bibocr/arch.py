"""Model architecture selection for the Bibocr pipeline.

The encoder is the ResNet backbone that won the architecture study; the old
two-conv encoder has been removed. Two widths exist, selected with the
``model.arch`` config key:

    python -m src.train.bibocr model.arch=slim   # default, widths 40/60/80
    python -m src.train.bibocr model.arch=base   # widths 64/128/256

Backbone (replaces the two conv+pool blocks; input is (B, 1, W, 48)):

    stem     conv 3x3, 1->w0, BN, ReLU                          W   x 48 x w0
    stage 1  basic block [conv3x3+BN, conv3x3+BN], identity     W   x 48 x w0
    stage 2  basic block, stride 2, 1x1 s2 projection, w0->w1   W/2 x 24 x w1
    stage 3  basic block, stride 2, 1x1 s2 projection, w1->w2   W/4 x 12 x w2
    adapter  conv 1x1, w2->60, BN, ReLU                         W/4 x 12 x 60

The flatten (12 x 60 = 720 per timestep) and the BiLSTM/dropout/logits head
are byte-identical in shape to the legacy model.

Loading a checkpoint requires the width it was trained with (slim vs base);
the state dicts are not interchangeable. Pre-ResNet (two-conv era) checkpoints
can no longer be loaded by this pipeline.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .config import BibocrTorchConfig
from .model import BibocrTorchModel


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
        out = self.bn1(self.conv1(value))
        torch.relu_(out)
        out = self.bn2(self.conv2(out))
        out.add_(self.skip(value))
        return torch.relu_(out)


class _StemStage1(nn.Module):
    """Stem conv (named ``conv`` for the checkpoint sniffer) + stage-1 block."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, width, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(width)
        self.block = BasicBlock(width, width, stride=1)

    def forward(self, value: Tensor) -> Tensor:
        out = self.bn(self.conv(value))
        torch.relu_(out)
        return self.block(out)


class _Stage3Adapter(nn.Module):
    """Stage-3 block + 1x1 adapter (named ``conv`` for the checkpoint sniffer)."""

    def __init__(self, in_channels: int, mid_channels: int, out_channels: int = 60) -> None:
        super().__init__()
        self.block = BasicBlock(in_channels, mid_channels, stride=2)
        self.conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, value: Tensor) -> Tensor:
        out = self.bn(self.conv(self.block(value)))
        return torch.relu_(out)


class Resnet60Model(BibocrTorchModel):
    """BibocrTorchModel with the conv/pool stack replaced by the ResNet backbone."""

    WIDTHS: tuple[int, int, int] = (64, 128, 256)

    def __init__(self, config: BibocrTorchConfig) -> None:
        super().__init__(config)
        w0, w1, w2 = self.WIDTHS
        self.layers[0] = _StemStage1(w0)
        self.layers[1] = BasicBlock(w0, w1, stride=2)  # replaces maxpool2d_0
        self.layers[2] = _Stage3Adapter(w1, w2)
        self.layers[3] = nn.Identity()  # replaces maxpool2d_1 (stride handled above)


class Resnet60SlimModel(Resnet60Model):
    """Same layout at slim widths."""

    WIDTHS = (40, 60, 80)


DEFAULT_ARCH = "slim"
MODELS: dict[str, type[BibocrTorchModel]] = {
    "slim": Resnet60SlimModel,
    "base": Resnet60Model,
    # historical names from the architecture study
    "resnet60_slim": Resnet60SlimModel,
    "resnet60": Resnet60Model,
}


def apply(arch: str = DEFAULT_ARCH) -> type[BibocrTorchModel]:
    """Route every model build in this process through the selected width."""
    from . import checkpoint as checkpoint_module
    from . import trainer as trainer_module

    key = (arch or DEFAULT_ARCH).strip().lower()
    if key not in MODELS:
        raise ValueError(f"Unknown model.arch {arch!r}; expected one of {sorted(MODELS)}.")
    model_class = MODELS[key]
    trainer_module.MODEL_CLASS = model_class
    checkpoint_module.MODEL_CLASS = model_class
    return model_class
