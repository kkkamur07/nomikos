"""Display-order CTC targets with logical-order references and predictions."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src.models.bibocr.checkpoint import (
    MODEL_CLASS,
    BibocrCheckpointError,
    load_bibocr_checkpoint,
    save_bibocr_checkpoint,
)
from src.models.bibocr.codec import CharacterCodec
from src.models.bibocr.config import default_model_config
from src.models.bibocr.data import BibocrLineDataset, collate_ctc
from src.models.bibocr.textorder import TEXT_ORDER_KEY, to_display_order, to_logical_order
from src.models.bibocr.trainer import _compute_ctc_metrics

SYRIAC = "ܕܹܝܢ܃ ܝ̣ܕܲܥܬ̣ܵܐ"
# Does not round trip through get_display: it starts with a combining mark.
LEADING_MARK = "\u0307\u071b\u0710\u0722 \u0710\u0722\u0710"
GREEK = "μῆνιν ἄειδε, θεά (12)"
LINE_HEIGHT = 48


def _clusters(text: str) -> list[str]:
    clusters: list[str] = []
    for character in text:
        if unicodedata.combining(character) and clusters:
            clusters[-1] += character
        else:
            clusters.append(character)
    return clusters


def _logits(ids: list[int], classes: int) -> torch.Tensor:
    """One-hot CTC logits: every id followed by a blank."""
    path = [step for token in ids for step in (token, 0)]
    return torch.nn.functional.one_hot(torch.tensor(path), classes).float()


def _dataset(root: Path, text: str, text_order: str) -> BibocrLineDataset:
    (root / "image").mkdir(parents=True)
    Image.new("L", (200, LINE_HEIGHT), 255).save(root / "image" / "line.png")
    (root / "gt_train.txt").write_text(f"line.png\t{text}\n", encoding="utf-8")
    codec = CharacterCodec.from_texts([text], text_order=text_order)
    return BibocrLineDataset(root, "train", codec, LINE_HEIGHT)


def test_syriac_round_trip_keeps_marks_on_their_base() -> None:
    display = to_display_order(SYRIAC)
    assert display != SYRIAC
    assert _clusters(display) == _clusters(SYRIAC)[::-1]
    assert to_logical_order(display) == SYRIAC


@pytest.mark.parametrize("text", [GREEK, "Arma virumque cano.", ""])
def test_left_to_right_text_is_unchanged(text: str) -> None:
    assert to_display_order(text) == text
    assert to_logical_order(text) == text


@pytest.mark.parametrize("text", [SYRIAC, LEADING_MARK])
def test_dataset_trains_on_display_order_and_scores_logical(tmp_path: Path, text: str) -> None:
    dataset = _dataset(tmp_path, text, "display")
    codec = dataset.codec
    batch = collate_ctc([dataset[0]])
    assert "".join(codec.charset[i] for i in batch["targets"].tolist()) == to_display_order(text)
    assert "".join(codec.charset[i] for i in batch["labels"][0].tolist()) == text
    assert batch["texts"] == [text]


def test_logical_order_keeps_the_old_targets(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, SYRIAC, "logical")
    assert dataset[0]["targets"].tolist() == dataset.codec.encode(SYRIAC).tolist()


def test_charset_does_not_depend_on_text_order() -> None:
    display = CharacterCodec.from_texts([SYRIAC], text_order="display")
    assert display.charset == CharacterCodec.from_texts([SYRIAC]).charset
    assert set(to_display_order(SYRIAC)) <= set(display.charset)


def test_perfect_display_output_decodes_to_logical_with_zero_cer(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, SYRIAC, "display")
    codec = dataset.codec
    batch = collate_ctc([dataset[0]])
    logits = _logits(batch["targets"].tolist(), codec.classes).unsqueeze(0)
    lengths = torch.tensor([logits.shape[1]])
    assert codec.decode_logits(logits, lengths) == [SYRIAC]
    assert f"PRED: {SYRIAC}\n" in codec.format_frame_distributions(logits[0], int(lengths[0]))
    metrics = _compute_ctc_metrics(
        SimpleNamespace(predictions=(logits, lengths), label_ids=batch["labels"]), codec
    )
    assert metrics["cer"] == 0.0


def test_unknown_text_order_is_rejected() -> None:
    with pytest.raises(ValueError, match="text_order"):
        CharacterCodec(("", "a"), "visual")


def test_checkpoint_stores_text_order_and_defaults_to_logical(tmp_path: Path) -> None:
    model = MODEL_CLASS(default_model_config(classes=3))
    with torch.no_grad():
        model(torch.zeros((1, 8, LINE_HEIGHT, 1)), image_lengths=torch.tensor([8]))
    path = tmp_path / "best.pt"
    save_bibocr_checkpoint(
        path, model, charset=["", "a", "b"], line_height=LINE_HEIGHT, text_order="display"
    )
    assert load_bibocr_checkpoint(path)[1].text_order == "display"

    raw = torch.load(path, weights_only=True)
    raw[TEXT_ORDER_KEY] = "visual"
    torch.save(raw, path)
    with pytest.raises(BibocrCheckpointError):
        load_bibocr_checkpoint(path)

    del raw[TEXT_ORDER_KEY]
    torch.save(raw, path)
    assert load_bibocr_checkpoint(path)[1].text_order == "logical"
