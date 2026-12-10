"""Inference adapters."""

from .bibocr import BibocrPredictor
from .trocr import TrOCRPredictor

__all__ = ["BibocrPredictor", "TrOCRPredictor"]
