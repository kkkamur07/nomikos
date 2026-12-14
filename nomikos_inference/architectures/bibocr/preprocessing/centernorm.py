"""Center normalization for BibOCR line images (exact match to training).

Mirrors ``src/models/bibocr/centernorm.py`` without importing PyTorch so it
ships inside the slim ``nomikos-inference`` runtime package. Parity with the
real training function is asserted by
``tests/inference/unit/test_bibocr_training_parity.py``.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

# Official Calamari / BibOCR defaults: extra_params=(4, 1.0, 0.3), line height 48.
RANGE = 4
SMOOTHNESS = 1.0
EXTRA = 0.3


def scale_to_h(img: np.ndarray, target_height: int) -> np.ndarray:
    """Resize ``img`` to ``target_height`` preserving aspect ratio."""
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8 pixels, got {img.dtype}")
    h, w = img.shape[:2]
    if h == target_height:
        return img
    if h == 0 or img.size == 0:
        return np.zeros(shape=(target_height, w) + img.shape[2:], dtype=img.dtype)
    scale = target_height * 1.0 / h
    target_width = int(np.maximum(round(scale * w), 1))
    interp = cv.INTER_AREA if scale <= 1 else cv.INTER_LINEAR
    return cv.resize(img, (target_width, target_height), interpolation=interp)


def _measure(line: np.ndarray) -> tuple[np.ndarray, int]:
    h, w = line.shape
    smoothed = cv.GaussianBlur(
        line, (0, 0), sigmaX=h * SMOOTHNESS, sigmaY=h * 0.5, borderType=cv.BORDER_CONSTANT
    )
    smoothed = smoothed + 0.001 * cv.blur(
        smoothed, (w, max(1, int(h * 0.5))), borderType=cv.BORDER_CONSTANT
    )
    a = np.argmax(smoothed, axis=0).astype(np.uint16)
    kernel = cv.getGaussianKernel(int((8.0 * h * EXTRA) + 1), h * EXTRA)
    center = cv.filter2D(a, cv.CV_16U, kernel, borderType=cv.BORDER_REFLECT).flatten()
    deltas = abs(np.arange(h)[:, np.newaxis] - center[np.newaxis, :])
    mad = np.mean(deltas[line != 0])
    r = int(1 + RANGE * mad)
    return center, r


def _dewarp(img: np.ndarray, cval: int) -> np.ndarray:
    if img.size == 0:
        return img
    temp = (img / 255).astype(np.float32)
    temp = np.amax(temp) - temp
    amax = np.amax(temp)
    if amax == 0:
        return (temp * 255).astype(np.uint8)
    inverted = temp * 1.0 / amax
    center, r = _measure(inverted)
    hpad = r
    padded = cv.copyMakeBorder(img, hpad, hpad, 0, 0, cv.BORDER_CONSTANT, value=(float(cval),))
    center = center + hpad - r
    new_h = 2 * r
    dewarped = [padded[c : c + new_h, i] for i, c in enumerate(center)]
    return np.swapaxes(np.array(dewarped, dtype=np.uint8), 1, 0)


def center_normalize(img: np.ndarray, target_height: int) -> np.ndarray:
    """Pre-scale to 1.5x target height, dewarp around ink center, scale to target."""
    intermediate_height = int(target_height * 1.5)
    if intermediate_height < img.shape[0]:
        img = scale_to_h(img, intermediate_height)
    cval = 1 if img.size == 0 else int(np.amax(img))
    dewarped = _dewarp(img, cval=cval)
    return scale_to_h(dewarped, target_height)


__all__ = ["EXTRA", "RANGE", "SMOOTHNESS", "center_normalize", "scale_to_h"]
