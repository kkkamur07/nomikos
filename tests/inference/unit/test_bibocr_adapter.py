"""Unit tests for the BibOCR ONNX Runtime adapter."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from nomikos_inference.architectures.bibocr.adapter import (
    BibocrUnavailableError,
    _checked_bibocr_session,
    run_bibocr_transcribe,
    run_bibocr_transcribe_many,
)


def _valid_metadata(**overrides: str) -> dict[str, str]:
    meta = {
        "format": "bibocr-onnx-v1",
        "architecture": "bibocr",
        "input_layout": "NHWC",
        "input_polarity": "ink_bright",
        "paper_value": "0",
        "classes": "4",
        "line_height": "48",
        "charset": json.dumps(["", "a", "b", "c"]),
        "blank_index": "0",
    }
    meta.update(overrides)
    return meta


def _fake_session(
    metadata: dict[str, str],
    *,
    inputs: tuple[str, ...] = ("image", "image_lengths"),
    outputs: tuple[str, ...] = ("logits", "out_len"),
):
    return SimpleNamespace(
        get_modelmeta=lambda: SimpleNamespace(custom_metadata_map=metadata),
        get_inputs=lambda: [SimpleNamespace(name=name) for name in inputs],
        get_outputs=lambda: [SimpleNamespace(name=name) for name in outputs],
    )


def _line_png_bytes() -> bytes:
    arr = np.full((48, 80), 230, dtype=np.uint8)
    arr[16:32, 10:70] = 30
    buf = BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_checked_bibocr_session_accepts_valid_metadata() -> None:
    session = _fake_session(_valid_metadata())
    checked, charset, line_height = _checked_bibocr_session(session)
    assert checked is session
    assert charset == ["", "a", "b", "c"]
    assert line_height == 48


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"format": "calamari-onnx-v1"}, "unsupported BibOCR ONNX artifact format"),
        ({"input_polarity": "paper_bright"}, "unsupported input polarity"),
        ({"paper_value": "255"}, "unsupported paper value"),
        ({"blank_index": "1"}, "unsupported blank index"),
        ({"classes": "1"}, "invalid classes"),
        ({"line_height": "0"}, "invalid line_height"),
        ({"charset": "{not-json"}, "invalid codec metadata"),
        ({"charset": json.dumps(["x", "a", "b", "c"])}, "invalid codec metadata"),
    ],
)
def test_checked_bibocr_session_rejects_invalid_metadata(
    override: dict[str, str], match: str
) -> None:
    session = _fake_session(_valid_metadata(**override))
    with pytest.raises(BibocrUnavailableError, match=match):
        _checked_bibocr_session(session)


def test_run_bibocr_transcribe_many_clamps_out_len_and_isolates_bad_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nomikos_inference.architectures.bibocr import adapter as bibocr_adapter
    from nomikos_inference.architectures.shared.transcribe import TranscribeLineFailure
    from nomikos_inference.contracts.transcribe import TranscribeRunResponse

    onnx_file = tmp_path / "best.onnx"
    onnx_file.write_bytes(b"stub")

    class _StubSession:
        def __init__(self, out_len_val: int) -> None:
            self.out_len_val = out_len_val

        def run(self, _outputs, _feed):
            logits = np.zeros((1, 3, 4), dtype=np.float32)
            logits[0, :, 1] = 5.0
            return [logits, np.asarray([self.out_len_val], dtype=np.int64)]

    # Negative out_len is clamped to 0 -> empty string, not slice-from-end.
    monkeypatch.setattr(
        bibocr_adapter,
        "_load_session",
        lambda *_args, **_kwargs: (_StubSession(-1), ["", "a", "b", "c"], 48),
    )
    outcomes = run_bibocr_transcribe_many(
        [_line_png_bytes(), b"not-an-image"],
        checkpoint_path=onnx_file,
    )
    assert isinstance(outcomes[0], TranscribeRunResponse)
    assert outcomes[0].text == ""
    assert isinstance(outcomes[1], TranscribeLineFailure)

    # All-failed batch re-raises rather than returning all TranscribeLineFailure.
    from PIL import UnidentifiedImageError

    with pytest.raises(UnidentifiedImageError):
        run_bibocr_transcribe_many([b"not-an-image"], checkpoint_path=onnx_file)


def test_run_bibocr_transcribe_rejects_empty_batch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one line image"):
        run_bibocr_transcribe_many([], checkpoint_path=tmp_path / "best.onnx")


def test_run_bibocr_transcribe_rejects_non_onnx_artifact(tmp_path: Path) -> None:
    pt = tmp_path / "best.pt"
    pt.write_bytes(b"not-onnx")
    with pytest.raises(BibocrUnavailableError, match=r"requires an \.onnx model"):
        run_bibocr_transcribe(_line_png_bytes(), checkpoint_path=pt)
