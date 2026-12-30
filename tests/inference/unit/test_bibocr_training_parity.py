"""Serving must reproduce the exact BibOCR v2 training preprocessing and decoding.

Imports the real training code (``src/models/bibocr/centernorm.py`` and
``src/models/bibocr/codec.py``) and asserts that the serving runtime under
``nomikos_inference/architectures/bibocr/`` produces byte-identical tensors and
identical greedy CTC decodings.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nomikos_inference.architectures.bibocr.adapter import _decode_greedy
from nomikos_inference.architectures.bibocr.preprocessing import (
    center_normalize,
    preprocess_line_array_to_bibocr_tensor,
    preprocess_line_image_bytes_to_bibocr_tensor,
)
from nomikos_inference.architectures.shared.bidi import reorder_display_to_logical
from tests.fixtures.paths import REPO_ROOT, TRANSCRIBE_LINE

_LINE_HEIGHT = 48
_CROP_SHAPES = [(31, 97), (73, 214), (48, 156), (96, 320), (25, 12), (48, 8)]


def _grayscale_crop(height: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    crop = np.full((height, width), 220, dtype=np.int16)
    crop += rng.integers(-20, 21, crop.shape)
    crop[
        height // 3 : max(height // 3 + 1, 2 * height // 3),
        max(0, width // 6) : max(1, 5 * width // 6),
    ] = 45
    return crop.clip(0, 255).astype(np.uint8)


def _load_training_centernorm():
    pytest.importorskip("torch")
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.models.bibocr.centernorm import (
        center_normalize as train_center_normalize,
    )
    from src.models.bibocr.centernorm import (
        load_line_image_centernorm,
    )

    return train_center_normalize, load_line_image_centernorm


def _load_training_codec():
    pytest.importorskip("torch")
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.models.bibocr.codec import CharacterCodec

    return CharacterCodec


@pytest.mark.parametrize(("height", "width"), _CROP_SHAPES, ids=lambda value: str(value))
def test_serving_bibocr_tensor_is_byte_identical_to_training_loader(
    tmp_path: Path, height: int, width: int
) -> None:
    train_center_normalize, load_line_image_centernorm = _load_training_centernorm()

    array = _grayscale_crop(height, width, seed=height * 1000 + width)
    path = tmp_path / f"line_{height}x{width}.png"
    Image.fromarray(array, mode="L").save(path, format="PNG")

    np.testing.assert_array_equal(
        center_normalize(array, _LINE_HEIGHT),
        train_center_normalize(array, _LINE_HEIGHT),
    )

    expected = load_line_image_centernorm(path, _LINE_HEIGHT).numpy()[None]
    assert expected.dtype == np.uint8

    from_bytes = preprocess_line_image_bytes_to_bibocr_tensor(
        path.read_bytes(), line_height=_LINE_HEIGHT
    )
    from_array = preprocess_line_array_to_bibocr_tensor(array, line_height=_LINE_HEIGHT)

    for label, actual in (("bytes", from_bytes), ("array", from_array)):
        assert actual.dtype == np.uint8, label
        assert actual.shape == expected.shape, label
        np.testing.assert_array_equal(
            actual,
            expected,
            err_msg=f"BibOCR train/serve tensor skew via {label} at {height}x{width}",
        )


def test_serving_bibocr_tensor_matches_training_on_real_manuscript_line() -> None:
    _, load_line_image_centernorm = _load_training_centernorm()

    expected = load_line_image_centernorm(TRANSCRIBE_LINE, _LINE_HEIGHT).numpy()[None]
    actual = preprocess_line_image_bytes_to_bibocr_tensor(
        TRANSCRIBE_LINE.read_bytes(), line_height=_LINE_HEIGHT
    )

    assert actual.dtype == np.uint8
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)
    # Ink-bright polarity: mostly paper (0), so mean must be well below midpoint.
    assert actual.mean() < 127


def test_uniform_blank_crop_does_not_crash_center_normalize() -> None:
    blank = np.full((48, 80), 255, dtype=np.uint8)
    tensor = preprocess_line_array_to_bibocr_tensor(blank, line_height=_LINE_HEIGHT)
    assert tensor.dtype == np.uint8
    assert tensor.shape[0] == 1 and tensor.shape[2] == _LINE_HEIGHT and tensor.shape[3] == 1


def test_one_pixel_tall_non_uniform_crop_does_not_crash_center_normalize() -> None:
    sliver = np.full((1, 40), 220, dtype=np.uint8)
    sliver[0, 10:30] = 40
    tensor = preprocess_line_array_to_bibocr_tensor(sliver, line_height=_LINE_HEIGHT)
    assert tensor.dtype == np.uint8
    assert tensor.shape[0] == 1 and tensor.shape[2] == _LINE_HEIGHT and tensor.shape[3] == 1


@pytest.mark.parametrize(
    "labels",
    [
        [0, 1, 1, 2, 0, 2, 3],
        [2, 2, 0, 3, 5, 1, 0, 1],
        [0, 1, 0, 1, 1],
        [1, 2, 0, 3, 1],
        [0, 2, 3, 0, 3, 4, 6, 0],
    ],
)
def test_bibocr_decoder_matches_training_codec(labels: list[int]) -> None:
    charset = ["", " ", "α", "β", "γ", ",", "."]
    codec = _load_training_codec()(tuple(charset))
    rng = np.random.default_rng(sum(labels))
    softmax = rng.uniform(0.0, 0.2, (len(labels), len(charset)))
    for frame, label in enumerate(labels):
        softmax[frame, label] = 0.7
    softmax /= softmax.sum(axis=1, keepdims=True)

    text, confidences = _decode_greedy(softmax, charset=charset)
    assert text == codec.decode_ctc(list(np.argmax(softmax, axis=1)))
    assert len(confidences) == len(text)


_DISPLAY_ORDER_PARITY_CASES = [
    # Vocalized East Syriac (Alqosh 65 line 0)
    "ܠܡܵܪܝ ܝܼܫܘܿܥܒܿܘܿܟܼܬܿ ܡܸܛܪܵܦܘܿܠܹܝܛܿܐ ܕܪܝܼܘܲܕܪܫܹܝܪ܀",
    # syriac-bibocr-v3 verified East & West Syriac outputs (Alqosh 65 & SMMJ 36)
    "ܝܗ̇܁ ܡܕܒ̇ܪܢܘ̣ܬ̣ܵܐ ܕܲܩܢܘ̇ܵܡܸܗ ܕܐ̄ܵܢܫ܀ ܚܕܐ ܡ̇ܢ",
    "ܕܝܢ܃ ܝ̣ܕܲܥܬܵܐ ܕܟܠܗܝܢ ܐܲܠܗܬ̣ܵܐ ܘܐ̄ܢܵܫܵܝܬ̣ܵܐ܃ ܕܬܲܠܗܸ",
    "ܡܬܕܟܪ ܡܫܬܡܥܢܘܬܐ",
    "ܘܒܪܬܝܬܐ ܩܒܠܬܘܢܝܗܝ܁",
    # Vocalized West Syriac with mixed punctuation and diacritics
    "ܕܹܝܢ܃ ܝ̣ܕܲܥܬ̣ܵܐ",
    # Multi-mark clusters (2 and 3 combining marks on one base)
    "ܐ\u0730\u0741ܒ\u0732\u0742\u0735",
    # Leading combining marks before RTL base
    "\u0735ܐܒ",
    "\u0735\u0741ܐܒ",
    # Digits and brackets inside Syriac
    "ܐܒ (123) ܓܕ",
    "ܐܒ 123 ܓܕ",
    "ܐ(\u0735\u0741ܒ)",
    "(ܐ\u0735\u0741)",
    # Mixed RTL + LTR
    "ܐ\u0735\u0741 a\u0301b ܒ\u0732",
    "abc ܐ\u0735\u0741ܒ def",
    # Pure LTR scripts (Greek with combining marks, Armenian, Coptic)
    "α\u0301\u0313βγ καὶ",
    "Հայերեն",
    "Ⲁⲃⲅ",
]


@pytest.mark.parametrize("logical_line", _DISPLAY_ORDER_PARITY_CASES)
def test_bibocr_display_order_decode_matches_training_python_bidi(logical_line: str) -> None:
    """Pure-Python L3 bidi in serving must match ``CharacterCodec.decode_logits`` 1:1."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("bidi")
    CharacterCodec = _load_training_codec()

    codec = CharacterCodec.from_texts([logical_line], text_order="display")
    display_target = codec.to_target_order(logical_line)
    target_ids = codec.encode(display_target).tolist()

    # Build synthetic CTC logits that emit display_target (separated by blanks so
    # repeated characters stay distinct).
    frames = max(1, len(target_ids) * 2 - 1)
    logits = np.full((frames, codec.classes), -5.0, dtype=np.float32)
    for pos, token_id in enumerate(target_ids):
        logits[pos * 2, token_id] = 4.0 + 0.1 * pos
        if pos + 1 < len(target_ids):
            logits[pos * 2 + 1, 0] = 6.0

    # Training decode via CharacterCodec.decode_logits (uses python-bidi)
    expected = codec.decode_logits(
        torch.from_numpy(logits).unsqueeze(0),
        torch.tensor([frames], dtype=torch.long),
    )[0]

    # Serving decode via _decode_greedy + pure-Python L3 reorder_display_to_logical
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    softmax = np.exp(shifted)
    softmax /= np.sum(softmax, axis=-1, keepdims=True)
    raw_text, raw_confidences = _decode_greedy(softmax, charset=list(codec.charset))
    actual, confidences = reorder_display_to_logical(raw_text, raw_confidences)

    assert actual == expected
    assert len(confidences) == len(actual)
    assert sorted(confidences) == pytest.approx(sorted(raw_confidences))
