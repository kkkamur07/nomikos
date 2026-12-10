"""PyTorch Bibocr OCR training, fine-tuning, and evaluation components."""

from .checkpoint import (
    BibocrCheckpointMetadata,
    load_bibocr_checkpoint,
    save_bibocr_checkpoint,
)
from .codec import CharacterCodec
from .config import BibocrTorchConfig, BibocrTorchLayerConfig, default_model_config
from .export import export_bibocr_onnx
from .model import BibocrTorchModel

__all__ = [
    "BibocrCheckpointMetadata",
    "BibocrTorchConfig",
    "BibocrTorchLayerConfig",
    "BibocrTorchModel",
    "CharacterCodec",
    "default_model_config",
    "export_bibocr_onnx",
    "load_bibocr_checkpoint",
    "save_bibocr_checkpoint",
]
"""Bibocr engine boundary.

The supported ``calamari-ocr`` distribution supplies its runtime; training and
inference adapters live in :mod:`src.train` and :mod:`src.inference` so the
project does not vendor a second copy.
"""
