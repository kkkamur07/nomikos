"""Load ``bibocr-pytorch-v1`` checkpoints for ONNX export."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

from nomikos_inference.export.bibocr.arch import (
    MODELS,
    Resnet60Model,
    Resnet60SlimModel,
)
from nomikos_inference.export.calamari.config import default_model_config


class BibocrCheckpointError(ValueError):
    """Raised when a BibOCR PyTorch checkpoint cannot be loaded."""


TextOrder = Literal["display", "logical"]


@dataclass(frozen=True)
class BibocrCheckpointMetadata:
    classes: int
    line_height: int
    charset: tuple[str, ...]
    blank_index: int = 0
    temperature: float = -1.0
    lstm_layers: int = 2
    arch: str = "slim"
    text_order: TextOrder = "logical"


def _detect_arch(
    state_dict: Mapping[str, Tensor], arch: str | None
) -> tuple[str, type[Resnet60Model]]:
    if arch is not None:
        key = arch.strip().lower()
        if key not in MODELS:
            raise BibocrCheckpointError(f"unsupported BibOCR arch: {arch!r}")
        model_cls = MODELS[key]
        canonical = "slim" if model_cls is Resnet60SlimModel else "base"
        return canonical, model_cls

    stem_weight = state_dict.get("layers.0.conv.weight")
    if not isinstance(stem_weight, Tensor) or stem_weight.ndim != 4:
        raise BibocrCheckpointError("BibOCR checkpoint is missing layers.0.conv.weight")
    stem_width = int(stem_weight.shape[0])
    if stem_width == Resnet60SlimModel.WIDTHS[0]:
        return "slim", Resnet60SlimModel
    if stem_width == Resnet60Model.WIDTHS[0]:
        return "base", Resnet60Model
    raise BibocrCheckpointError(
        f"cannot infer BibOCR arch from stem width {stem_width} "
        f"(expected {Resnet60SlimModel.WIDTHS[0]} for slim or {Resnet60Model.WIDTHS[0]} for base)"
    )


def _metadata_from_checkpoint(
    checkpoint: Mapping[str, object], *, arch_name: str
) -> BibocrCheckpointMetadata:
    classes = checkpoint.get("classes")
    line_height = checkpoint.get("line_height")
    charset = checkpoint.get("charset")
    temperature = checkpoint.get("temperature", -1.0)
    blank_index = checkpoint.get("blank_index", 0)
    lstm_layers = checkpoint.get("lstm_layers", 2)
    raw_text_order = checkpoint.get("text_order", "logical")
    if (
        not isinstance(classes, int)
        or isinstance(classes, bool)
        or classes < 2
        or not isinstance(line_height, int)
        or isinstance(line_height, bool)
        or line_height < 1
        or not isinstance(charset, list)
        or len(charset) != classes
        or not all(isinstance(character, str) for character in charset)
        or charset[0] != ""
        or isinstance(blank_index, bool)
        or blank_index != 0
        or not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(float(temperature))
        or not isinstance(lstm_layers, int)
        or isinstance(lstm_layers, bool)
        or lstm_layers < 1
    ):
        raise BibocrCheckpointError("invalid BibOCR checkpoint metadata")
    if raw_text_order == "display":
        text_order: TextOrder = "display"
    elif raw_text_order == "logical":
        text_order = "logical"
    else:
        raise BibocrCheckpointError(f"invalid BibOCR checkpoint text_order: {raw_text_order!r}")
    return BibocrCheckpointMetadata(
        classes=classes,
        line_height=line_height,
        charset=tuple(charset),
        blank_index=0,
        temperature=float(temperature),
        lstm_layers=lstm_layers,
        arch=arch_name,
        text_order=text_order,
    )


def load_bibocr_checkpoint(
    checkpoint_path: Path,
    *,
    arch: str | None = None,
) -> tuple[Resnet60Model, BibocrCheckpointMetadata]:
    """Load and materialize a ``bibocr-pytorch-v1`` checkpoint on CPU."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise BibocrCheckpointError(
            f"unable to load BibOCR checkpoint: {checkpoint_path}"
        ) from error

    if not isinstance(checkpoint, Mapping) or checkpoint.get("format") not in (
        "bibocr-pytorch-v1",
        "calamari-pytorch-v1",
    ):
        raise BibocrCheckpointError("unsupported BibOCR checkpoint format")

    state_dict = checkpoint.get("state_dict")
    if (
        not isinstance(state_dict, Mapping)
        or not state_dict
        or not all(
            isinstance(name, str) and isinstance(value, Tensor)
            for name, value in state_dict.items()
        )
    ):
        raise BibocrCheckpointError("invalid BibOCR checkpoint state_dict")

    arch_name, model_cls = _detect_arch(state_dict, arch)
    metadata = _metadata_from_checkpoint(checkpoint, arch_name=arch_name)
    model = model_cls(
        default_model_config(
            classes=metadata.classes,
            temperature=metadata.temperature,
            lstm_layers=metadata.lstm_layers,
        )
    )
    with torch.no_grad():
        model(
            torch.zeros((1, 8, metadata.line_height, 1), dtype=torch.float32),
            image_lengths=torch.tensor([8]),
        )
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, TypeError, ValueError) as error:
        raise BibocrCheckpointError(
            "BibOCR checkpoint state_dict is incompatible with the model"
        ) from error
    model.eval()
    return model, metadata


__all__ = [
    "BibocrCheckpointError",
    "BibocrCheckpointMetadata",
    "load_bibocr_checkpoint",
]
