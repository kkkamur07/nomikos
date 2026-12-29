"""The trainer-side BibOCR exporter must produce a servable ONNX artifact.

``src/models/bibocr/export.py::export_bibocr_onnx`` is the entry point the
cluster export path calls. This test exports a random-weight ResNet slim
checkpoint through that entry point and holds the result to the serving
contract: the real BibOCR adapter opens it, every representative width runs,
logits match the Torch model, and the metadata key set is complete.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from nomikos_inference.architectures.bibocr.adapter import _load_session  # noqa: E402
from src.models.bibocr.arch import Resnet60SlimModel  # noqa: E402
from src.models.bibocr.checkpoint import save_bibocr_checkpoint  # noqa: E402
from src.models.bibocr.config import default_model_config  # noqa: E402
from src.models.bibocr.export import export_bibocr_onnx  # noqa: E402
from src.models.bibocr.textorder import TEXT_ORDER_KEY, TextOrder  # noqa: E402

LINE_HEIGHT = 48
CHARSET = ["", " ", "a", "b", "c", "d", "e"]
WIDTHS = [8, 64, 517, 1200]

REQUIRED_METADATA_KEYS = frozenset(
    {
        "format",
        "architecture",
        "input_layout",
        "input_polarity",
        "paper_value",
        "classes",
        "line_height",
        "charset",
        "blank_index",
        TEXT_ORDER_KEY,
    }
)


def _tiny_checkpoint(path: Path, *, text_order: TextOrder = "logical") -> Resnet60SlimModel:
    """A random-weight ResNet slim model saved in ``bibocr-pytorch-v1`` format."""
    torch.manual_seed(7)
    model = Resnet60SlimModel(
        default_model_config(classes=len(CHARSET), temperature=-1.0, lstm_layers=2)
    )
    with torch.no_grad():
        model(
            torch.zeros((1, 8, LINE_HEIGHT, 1), dtype=torch.float32),
            image_lengths=torch.tensor([8]),
        )
    model.eval()
    save_bibocr_checkpoint(
        path, model, charset=CHARSET, line_height=LINE_HEIGHT, text_order=text_order
    )
    return model


def _line_tensor(width: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + width)
    canvas = rng.integers(0, 256, size=(LINE_HEIGHT, width)).astype(np.uint8)
    canvas[8:40, 2 : max(3, width - 2)] = 255
    return canvas.reshape(1, width, LINE_HEIGHT, 1).astype(np.float32)


def test_trainer_export_produces_a_servable_artifact(tmp_path: Path) -> None:
    model = _tiny_checkpoint(tmp_path / "best.pt")
    destination = tmp_path / "best.onnx"
    export_bibocr_onnx(destination.parent / "best.pt", destination)

    embedded = {entry.key: entry.value for entry in onnx.load(str(destination)).metadata_props}
    assert REQUIRED_METADATA_KEYS.issubset(frozenset(embedded))
    assert embedded[TEXT_ORDER_KEY] == "logical"

    session, charset, line_height, *rest = _load_session(str(destination), None)
    assert line_height == LINE_HEIGHT
    assert len(charset) == len(CHARSET)
    if rest:
        assert rest == ["logical"]

    out_lens: list[int] = []
    with torch.no_grad():
        for width in WIDTHS:
            tensor = _line_tensor(width)
            feed = {
                "image": tensor,
                "image_lengths": np.asarray([tensor.shape[1]], dtype=np.int64),
            }
            logits, out_len = (
                np.asarray(part) for part in session.run(["logits", "out_len"], feed)
            )
            expected = model(
                torch.from_numpy(tensor), image_lengths=torch.tensor([tensor.shape[1]])
            )
            assert int(np.asarray(out_len)[0]) == int(expected["out_len"].numpy()[0])
            assert float(np.max(np.abs(logits - expected["logits"].numpy()))) < 1e-4
            out_lens.append(int(np.asarray(out_len)[0]))
    assert out_lens == sorted(out_lens) and len(set(out_lens)) == len(out_lens)


@pytest.mark.parametrize("text_order", ["display", "logical"])
def test_trainer_export_writes_text_order_metadata(tmp_path: Path, text_order: TextOrder) -> None:
    checkpoint = tmp_path / f"{text_order}.pt"
    destination = tmp_path / f"{text_order}.onnx"
    _tiny_checkpoint(checkpoint, text_order=text_order)

    metadata = export_bibocr_onnx(checkpoint, destination)
    assert metadata.text_order == text_order

    embedded = {entry.key: entry.value for entry in onnx.load(str(destination)).metadata_props}
    assert embedded[TEXT_ORDER_KEY] == text_order
