"""Parity tests for ``nomikos_inference/export/bibocr`` ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from nomikos_inference.architectures.bibocr.adapter import (  # noqa: E402
    _load_session,
    run_bibocr_transcribe,
)
from nomikos_inference.export.bibocr import (  # noqa: E402
    BibocrCheckpointError,
    Resnet60Model,
    Resnet60SlimModel,
    export_bibocr_onnx,
)
from nomikos_inference.export.calamari.config import default_model_config  # noqa: E402

LINE_HEIGHT = 48
CHARSET = ["", " ", "a", "b", "c", "d", "e"]
WIDTHS = [1, 8, 64, 517, 1200]
_UNSET = object()


def _save_bibocr_checkpoint(
    path: Path,
    model_cls: type[Resnet60Model],
    *,
    text_order: object = _UNSET,
) -> Resnet60Model:
    torch.manual_seed(11)
    model = model_cls(default_model_config(classes=len(CHARSET), temperature=-1.0, lstm_layers=2))
    with torch.no_grad():
        model(
            torch.zeros((1, 8, LINE_HEIGHT, 1), dtype=torch.float32),
            image_lengths=torch.tensor([8]),
        )
    model.eval()
    payload: dict[str, object] = {
        "format": "bibocr-pytorch-v1",
        "classes": len(CHARSET),
        "line_height": LINE_HEIGHT,
        "charset": CHARSET,
        "blank_index": 0,
        "temperature": -1.0,
        "lstm_layers": 2,
        "state_dict": model.state_dict(),
    }
    if text_order is not _UNSET:
        payload["text_order"] = text_order
    torch.save(payload, path)
    return model


@pytest.mark.parametrize(
    ("arch_name", "model_cls"),
    [("slim", Resnet60SlimModel), ("base", Resnet60Model)],
)
def test_bibocr_onnx_export_matches_pytorch_across_widths(
    tmp_path: Path, arch_name: str, model_cls: type[Resnet60Model]
) -> None:
    ckpt_path = tmp_path / f"{arch_name}.pt"
    onnx_path = tmp_path / f"{arch_name}.onnx"
    model = _save_bibocr_checkpoint(ckpt_path, model_cls)

    metadata = export_bibocr_onnx(ckpt_path, onnx_path)
    assert metadata.arch == arch_name
    assert metadata.classes == len(CHARSET)
    assert metadata.line_height == LINE_HEIGHT
    assert metadata.text_order == "logical"

    session, charset, line_height, text_order = _load_session(str(onnx_path), None)
    assert charset == CHARSET
    assert line_height == LINE_HEIGHT
    assert text_order == "logical"

    rng = np.random.default_rng(42)
    with torch.no_grad():
        for width in WIDTHS:
            tensor = rng.integers(0, 256, size=(1, width, LINE_HEIGHT, 1), dtype=np.uint8).astype(
                np.float32
            )
            lengths = np.asarray([width], dtype=np.int64)
            ort_logits, ort_len = session.run(
                ["logits", "out_len"], {"image": tensor, "image_lengths": lengths}
            )
            pt_out = model(torch.from_numpy(tensor), image_lengths=torch.from_numpy(lengths))
            assert int(np.asarray(ort_len)[0]) == int(pt_out["out_len"].numpy()[0])
            assert float(np.max(np.abs(np.asarray(ort_logits) - pt_out["logits"].numpy()))) < 1e-4


@pytest.mark.parametrize(
    ("saved_text_order", "expected_text_order"),
    [
        (_UNSET, "logical"),
        ("logical", "logical"),
        ("display", "display"),
    ],
)
def test_bibocr_onnx_export_round_trips_text_order(
    tmp_path: Path, saved_text_order: object, expected_text_order: str
) -> None:
    ckpt_path = tmp_path / "slim.pt"
    onnx_path = tmp_path / "slim.onnx"
    _save_bibocr_checkpoint(ckpt_path, Resnet60SlimModel, text_order=saved_text_order)

    metadata = export_bibocr_onnx(ckpt_path, onnx_path)
    assert metadata.text_order == expected_text_order

    embedded = {entry.key: entry.value for entry in onnx.load(str(onnx_path)).metadata_props}
    assert embedded["text_order"] == expected_text_order

    _, _, _, loaded_text_order = _load_session(str(onnx_path), None)
    assert loaded_text_order == expected_text_order


@pytest.mark.parametrize("bad_text_order", ["rtl", "", "visual", 123, None])
def test_bibocr_onnx_export_rejects_invalid_text_order(
    tmp_path: Path, bad_text_order: object
) -> None:
    ckpt_path = tmp_path / "bad.pt"
    onnx_path = tmp_path / "bad.onnx"
    _save_bibocr_checkpoint(ckpt_path, Resnet60SlimModel, text_order=bad_text_order)

    with pytest.raises(BibocrCheckpointError, match="text_order"):
        export_bibocr_onnx(ckpt_path, onnx_path)


def test_exported_bibocr_onnx_runs_through_runtime_adapter(tmp_path: Path) -> None:
    from io import BytesIO

    from PIL import Image

    ckpt_path = tmp_path / "slim.pt"
    onnx_path = tmp_path / "slim.onnx"
    _save_bibocr_checkpoint(ckpt_path, Resnet60SlimModel)
    export_bibocr_onnx(ckpt_path, onnx_path)

    arr = np.full((48, 120), 230, dtype=np.uint8)
    arr[14:34, 10:110] = 35
    buf = BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")

    result = run_bibocr_transcribe(buf.getvalue(), checkpoint_path=onnx_path)
    assert isinstance(result.text, str)
    assert 0.0 <= result.confidence <= 1.0
