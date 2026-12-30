"""Tensor-only checkpoint persistence for PyTorch Bibocr models."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .config import default_model_config
from .model import BibocrTorchModel
from .textorder import TEXT_ORDER_KEY, TextOrder, require_text_order

from .arch import DEFAULT_ARCH as _DEFAULT_ARCH, MODELS as _ARCH_MODELS

# Rebound by src.models.bibocr.arch.apply(); slim is the default encoder width.
MODEL_CLASS: type[BibocrTorchModel] = _ARCH_MODELS[_DEFAULT_ARCH]


class BibocrCheckpointError(ValueError):
    """Base error raised for an unusable Bibocr checkpoint."""


@dataclass(frozen=True)
class BibocrCheckpointMetadata:
    classes: int
    line_height: int
    charset: tuple[str, ...]
    blank_index: int = 0
    temperature: float = -1.0
    lstm_layers: int = 1
    text_order: TextOrder = "logical"
    center_normalization: bool = True


def save_bibocr_checkpoint(
    checkpoint_path: Path,
    model: BibocrTorchModel,
    *,
    charset: Sequence[str],
    line_height: int,
    temperature: float = -1.0,
    text_order: TextOrder = "logical",
    center_normalization: bool = True,
) -> None:
    """Save a portable model checkpoint without executable Python objects."""
    if not charset or charset[0] != "":
        raise ValueError("Bibocr charsets must reserve index zero as the blank string.")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "bibocr-pytorch-v1",
            "classes": len(charset),
            "line_height": line_height,
            "charset": list(charset),
            "blank_index": 0,
            "temperature": temperature,
            "lstm_layers": sum(layer.kind == "bilstm" for layer in model.config.layers),
            TEXT_ORDER_KEY: require_text_order(text_order),
            "center_normalization": bool(center_normalization),
            "state_dict": model.state_dict(),
        },
        checkpoint_path,
    )


def load_bibocr_checkpoint(
    checkpoint_path: Path,
    *,
    dropout_rate: float = 0.3,
) -> tuple[BibocrTorchModel, BibocrCheckpointMetadata]:
    """Safely load and materialize a `bibocr-pytorch-v1` checkpoint."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise BibocrCheckpointError(
            f"Unable to safely load Bibocr checkpoint: {checkpoint_path}"
        ) from error

    # "calamari-pytorch-v1" is the legacy name of the same format (pre-rename checkpoints).
    if not isinstance(checkpoint, Mapping) or checkpoint.get("format") not in ("bibocr-pytorch-v1", "calamari-pytorch-v1"):
        raise BibocrCheckpointError("Unsupported Bibocr checkpoint format.")
    metadata = _metadata_from_checkpoint(checkpoint)
    state_dict = checkpoint.get("state_dict")
    if (
        not isinstance(state_dict, Mapping)
        or not state_dict
        or not all(
            isinstance(name, str) and isinstance(value, Tensor)
            for name, value in state_dict.items()
        )
    ):
        raise BibocrCheckpointError("Invalid Bibocr checkpoint state dictionary.")

    conv0_filters, conv1_filters = _conv_filters_from_state_dict(state_dict)
    model = MODEL_CLASS(
        default_model_config(
            classes=metadata.classes,
            temperature=metadata.temperature,
            lstm_layers=metadata.lstm_layers,
            dropout_rate=dropout_rate,
            conv0_filters=conv0_filters,
            conv1_filters=conv1_filters,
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
            "Bibocr checkpoint state dictionary is incompatible with the model."
        ) from error
    model.eval()
    return model, metadata


def _metadata_from_checkpoint(checkpoint: Mapping[str, object]) -> BibocrCheckpointMetadata:
    classes = checkpoint.get("classes")
    line_height = checkpoint.get("line_height")
    charset = checkpoint.get("charset")
    temperature = checkpoint.get("temperature", -1.0)
    blank_index = checkpoint.get("blank_index", 0)
    lstm_layers = checkpoint.get("lstm_layers", 1)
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
        or blank_index != 0
        or not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(float(temperature))
        or not isinstance(lstm_layers, int)
        or isinstance(lstm_layers, bool)
        or lstm_layers < 1
    ):
        raise BibocrCheckpointError("Invalid Bibocr checkpoint metadata.")
    try:
        text_order = require_text_order(checkpoint.get(TEXT_ORDER_KEY, "logical"))
    except ValueError as error:
        raise BibocrCheckpointError("Invalid Bibocr checkpoint metadata.") from error
    return BibocrCheckpointMetadata(
        classes=classes,
        line_height=line_height,
        charset=tuple(charset),
        blank_index=0,
        temperature=float(temperature),
        lstm_layers=lstm_layers,
        text_order=text_order,
        center_normalization=bool(checkpoint.get("center_normalization", True)),
    )


def _conv_filters_from_state_dict(state_dict: Mapping[str, Tensor]) -> tuple[int, int]:
    """Read CNN widths from a checkpoint so 40/60 and 60/80 nets both load."""
    first = state_dict.get("layers.0.conv.weight")
    second = state_dict.get("layers.2.conv.weight")
    if (
        not isinstance(first, Tensor)
        or not isinstance(second, Tensor)
        or first.ndim != 4
        or second.ndim != 4
        or first.shape[0] < 1
        or second.shape[0] < 1
    ):
        raise BibocrCheckpointError("Bibocr checkpoint is missing convolution weights.")
    return int(first.shape[0]), int(second.shape[0])
