"""Official Calamari center normalization for line images (core default).

Port of calamari_ocr (v2.3.1) CenterNormalizerProcessor + scale_to_h
(calamari_ocr/ocr/dataset/imageprocessors/{center_normalizer,
scale_to_height_processor}.py), with cv2 for all heavy ops exactly like the
original. Instead of a plain proportional resize to 48 px, the line's
vertical center of ink mass is estimated per column (Gaussian-smoothed),
each column is shifted so that curve becomes straight and centered
("dewarping"), the crop height is set from the ink spread (2*r), and only
then is the line scaled to the target height.

``load_line_image_centernorm`` is the pipeline's default line loader: PIL
loads grayscale (white background, like the official pipeline input), center
normalization runs on that, and the result is inverted to the repo's
ink-bright convention (ink = 255, paper = 0).
"""

from __future__ import annotations

import cv2 as cv
import numpy
import torch
from PIL import Image

# Official defaults: extra_params=(4, 1.0, 0.3), line height 48.
RANGE = 4
SMOOTHNESS = 1.0
EXTRA = 0.3


def scale_to_h(img: numpy.ndarray, target_height: int) -> numpy.ndarray:
    assert img.dtype == numpy.uint8
    h, w = img.shape[:2]
    if h == target_height:
        return img
    if h == 0 or img.size == 0:
        return numpy.zeros(shape=(target_height, w) + img.shape[2:], dtype=img.dtype)
    scale = target_height * 1.0 / h
    target_width = numpy.maximum(round(scale * w), 1)
    interp = cv.INTER_AREA if scale <= 1 else cv.INTER_LINEAR
    return cv.resize(img, (target_width, target_height), interpolation=interp)


def _measure(line: numpy.ndarray) -> tuple[numpy.ndarray, int]:
    h, w = line.shape
    smoothed = cv.GaussianBlur(
        line, (0, 0), sigmaX=h * SMOOTHNESS, sigmaY=h * 0.5, borderType=cv.BORDER_CONSTANT
    )
    smoothed += 0.001 * cv.blur(smoothed, (w, int(h * 0.5)), borderType=cv.BORDER_CONSTANT)
    a = numpy.argmax(smoothed, axis=0).astype(numpy.uint16)
    kernel = cv.getGaussianKernel(int((8.0 * h * EXTRA) + 1), h * EXTRA)
    center = cv.filter2D(a, cv.CV_16U, kernel, borderType=cv.BORDER_REFLECT).flatten()
    deltas = abs(numpy.arange(h)[:, numpy.newaxis] - center[numpy.newaxis, :])
    mad = numpy.mean(deltas[line != 0])
    r = int(1 + RANGE * mad)
    return center, r


def _dewarp(img: numpy.ndarray, cval: int) -> numpy.ndarray:
    if img.size == 0:
        return img
    temp = (img / 255).astype(numpy.float32)
    temp = numpy.amax(temp) - temp
    amax = numpy.amax(temp)
    if amax == 0:
        return (temp * 255).astype(numpy.uint8)
    inverted = temp * 1.0 / amax
    center, r = _measure(inverted)
    hpad = r
    padded = cv.copyMakeBorder(img, hpad, hpad, 0, 0, cv.BORDER_CONSTANT, value=cval)
    center = center + hpad - r
    new_h = 2 * r
    rows = center[numpy.newaxis, :] + numpy.arange(new_h)[:, numpy.newaxis]
    cols = numpy.arange(img.shape[1])[numpy.newaxis, :]
    return numpy.ascontiguousarray(padded[rows, cols])


def center_normalize(img: numpy.ndarray, target_height: int) -> numpy.ndarray:
    """Official normalize(): pre-scale to 1.5x target, dewarp, scale to target."""
    intermediate_height = int(target_height * 1.5)
    if intermediate_height < img.shape[0]:
        img = scale_to_h(img, intermediate_height)
    cval = 1 if img.size == 0 else int(numpy.amax(img))
    dewarped = _dewarp(img, cval=cval)
    return scale_to_h(dewarped, target_height)


def load_line_image_centernorm(path, line_height):
    """Grayscale -> center-normalize -> ink-bright line tensor."""
    with Image.open(path) as source:
        gray = numpy.asarray(source.convert("L"), dtype=numpy.uint8)
    normalized = center_normalize(gray, line_height)
    ink_bright = 255 - normalized  # repo convention: ink = 255, paper = 0
    return torch.from_numpy(ink_bright.T.copy()).unsqueeze(-1)
