"""BibOCR line preprocessing for the ONNX inference runtime.

**Serving must reproduce the training loader exactly.** Every BibOCR v2 model
in the registry was trained through
``src/models/bibocr/centernorm.py::load_line_image_centernorm``:

1. ``Image.convert("L")`` (grayscale, paper-bright uint8),
2. ``center_normalize(gray, line_height)`` (per-column ink-center dewarping +
   OpenCV scaling to ``line_height``),
3. polarity inversion ``255 - normalized`` (ink = 255, paper = 0),
4. transpose to ``(1, time, line_height, 1)`` uint8 (the ONNX graph divides by
   255 itself).

Parity with the real training loader is asserted by
``tests/inference/unit/test_bibocr_training_parity.py``.
"""

from __future__ import annotations

import numpy as np

from nomikos_inference.admission import open_image_bytes
from nomikos_inference.architectures.bibocr.preprocessing.centernorm import center_normalize


def preprocess_line_image_bytes_to_bibocr_tensor(
    image_bytes: bytes,
    *,
    line_height: int = 48,
) -> np.ndarray:
    """Return BibOCR model input for encoded image bytes."""
    with open_image_bytes(image_bytes) as image:
        image_array = np.asarray(image.convert("L"), dtype=np.uint8)
    return preprocess_line_array_to_bibocr_tensor(image_array, line_height=line_height)


def preprocess_line_array_to_bibocr_tensor(
    image: np.ndarray,
    *,
    line_height: int = 48,
) -> np.ndarray:
    """Return BibOCR model input for a grayscale uint8 line array.

    Matches ``src/models/bibocr/centernorm.py::load_line_image_centernorm``
    without PyTorch: center-normalize, invert to ink-bright, transpose to
    ``(1, time, height, 1)`` uint8.
    """
    if line_height <= 0:
        raise ValueError("line_height must be positive")
    if image.ndim != 2:
        raise ValueError(f"expected a grayscale height x width array, got shape {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"expected uint8 pixels, got {image.dtype}")
    if image.size == 0:
        raise ValueError("line image is empty")

    normalized = center_normalize(image, line_height)
    ink_bright = 255 - normalized
    return np.ascontiguousarray(ink_bright.T)[None, :, :, None]


__all__ = [
    "preprocess_line_array_to_bibocr_tensor",
    "preprocess_line_image_bytes_to_bibocr_tensor",
]
