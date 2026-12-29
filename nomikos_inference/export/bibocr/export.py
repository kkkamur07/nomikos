"""Export a BibOCR PyTorch checkpoint as a self-contained dynamic-width ONNX graph."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor, nn

from nomikos_inference.export.bibocr.arch import Resnet60Model
from nomikos_inference.export.bibocr.checkpoint import (
    BibocrCheckpointMetadata,
    load_bibocr_checkpoint,
)


def export_bibocr_onnx(
    checkpoint_path: Path,
    destination: Path,
    *,
    opset_version: int = 17,
    arch: str | None = None,
) -> BibocrCheckpointMetadata:
    """Export a BibOCR checkpoint to ``bibocr-onnx-v1`` and embed metadata."""
    model, metadata = load_bibocr_checkpoint(checkpoint_path, arch=arch)
    wrapper = _BibocrONNXWrapper(model).eval()
    dummy_image = torch.zeros((1, 8, metadata.line_height, 1), dtype=torch.float32)
    dummy_lengths = torch.tensor([8], dtype=torch.long)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            wrapper,
            (dummy_image, dummy_lengths),
            destination,
            input_names=["image", "image_lengths"],
            output_names=["logits", "out_len"],
            dynamic_axes={
                "image": {1: "time"},
                "logits": {1: "time"},
            },
            opset_version=opset_version,
            dynamo=False,
            do_constant_folding=True,
        )
    except Exception as error:
        raise RuntimeError(f"unable to export BibOCR ONNX artifact: {destination}") from error

    try:
        import onnx

        onnx_model = onnx.load(destination)
        del onnx_model.metadata_props[:]
        for key, value in _metadata_values(metadata).items():
            prop = onnx_model.metadata_props.add()
            prop.key = key
            prop.value = value
        onnx.checker.check_model(onnx_model)
        onnx.save(onnx_model, destination)
    except Exception as error:
        raise RuntimeError(f"unable to embed BibOCR ONNX metadata: {destination}") from error
    return metadata


class _BibocrONNXWrapper(nn.Module):
    def __init__(self, model: Resnet60Model) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: Tensor, image_lengths: Tensor) -> tuple[Tensor, Tensor]:
        outputs = self.model(image, image_lengths=image_lengths)
        return outputs["logits"], outputs["out_len"]


def _metadata_values(metadata: BibocrCheckpointMetadata) -> dict[str, str]:
    return {
        "format": "bibocr-onnx-v1",
        "architecture": "bibocr",
        "arch": metadata.arch,
        "input_layout": "NHWC",
        "input_polarity": "ink_bright",
        "paper_value": "0",
        "classes": str(metadata.classes),
        "line_height": str(metadata.line_height),
        "charset": json.dumps(list(metadata.charset), ensure_ascii=False),
        "blank_index": str(metadata.blank_index),
        "temperature": repr(metadata.temperature),
        "lstm_layers": str(metadata.lstm_layers),
        "text_order": metadata.text_order,
    }


__all__ = ["export_bibocr_onnx"]
