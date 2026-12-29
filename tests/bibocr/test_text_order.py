"""Display-order CTC targets with logical-order references and predictions."""

from __future__ import annotations

import json
import logging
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
from src.models.bibocr.data import BibocrLineDataset, LineSample, collate_ctc
from src.models.bibocr.textorder import TEXT_ORDER_KEY, to_display_order, to_logical_order
from src.models.bibocr.trainer import (
    BibocrTrainingSettings,
    _compute_ctc_metrics,
    _initial_model,
)

SYRIAC = "ܕܹܝܢ܃ ܝ̣ܕܲܥܬ̣ܵܐ"
# Unmatched brackets mirror under UAX #9 in RTL context ('[' -> ']', '(' -> ')').
SYRIAC_UNMATCHED_BRACKET = "[ܕܹܝܢ܃ ܝ̣ܕܲܥܬ̣ܵܐ"
SYRIAC_UNMATCHED_PAREN = "ܕܹܝܢ (ܝ̣ܕܲܥܬ̣ܵܐ"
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


def _settings(
    *,
    mode: str = "train",
    checkpoint: Path | None = None,
    line_height: int = LINE_HEIGHT,
    text_order: str = "display",
) -> BibocrTrainingSettings:
    return BibocrTrainingSettings(
        epochs=1,
        batch_size=2,
        workers=0,
        learning_rate=1e-4,
        weight_decay=0.01,
        line_height=line_height,
        device="cpu",
        temperature=-1.0,
        lstm_layers=1,
        checkpoint=checkpoint,
        mode=mode,
        text_order=text_order,
    )


def _save_tiny_checkpoint(
    path: Path, charset: list[str], *, text_order: str = "logical"
) -> None:
    model = MODEL_CLASS(default_model_config(classes=len(charset)))
    with torch.no_grad():
        model(torch.zeros((1, 8, LINE_HEIGHT, 1)), image_lengths=torch.tensor([8]))
    save_bibocr_checkpoint(
        path, model, charset=charset, line_height=LINE_HEIGHT, text_order=text_order
    )


@pytest.mark.parametrize(
    ("text", "expected_mirror"),
    [
        (SYRIAC_UNMATCHED_BRACKET, "]"),
        (SYRIAC_UNMATCHED_PAREN, ")"),
    ],
)
def test_display_codec_and_dataset_handle_unmatched_mirrored_brackets(
    tmp_path: Path, text: str, expected_mirror: str
) -> None:
    assert expected_mirror not in text
    assert expected_mirror in to_display_order(text)

    codec = CharacterCodec.from_texts([text], text_order="display")
    assert expected_mirror in codec.charset
    assert set(text) <= set(codec.charset)
    assert set(to_display_order(text)) <= set(codec.charset)

    dataset = _dataset(tmp_path, text, "display")
    batch = collate_ctc([dataset[0]])
    assert "".join(dataset.codec.charset[i] for i in batch["targets"].tolist()) == to_display_order(
        text
    )
    logits = _logits(batch["targets"].tolist(), dataset.codec.classes).unsqueeze(0)
    lengths = torch.tensor([logits.shape[1]])
    assert dataset.codec.decode_logits(logits, lengths) == [text]


@pytest.mark.parametrize(
    ("text", "expected_mirror"),
    [
        (SYRIAC_UNMATCHED_BRACKET, "]"),
        (SYRIAC_UNMATCHED_PAREN, ")"),
    ],
)
def test_finetune_charset_expansion_includes_mirrored_brackets(
    tmp_path: Path, text: str, expected_mirror: str
) -> None:
    checkpoint = tmp_path / "base.pt"
    base_charset = ["", *sorted(set(SYRIAC))]
    _save_tiny_checkpoint(checkpoint, base_charset, text_order="display")

    samples = [LineSample(image_path=tmp_path / "line.png", text=text, language="syriac")]
    _, codec = _initial_model(
        samples, _settings(mode="finetune", checkpoint=checkpoint, text_order="display")
    )
    assert expected_mirror in codec.charset
    assert set(text) <= set(codec.charset)
    assert codec.encode(codec.to_target_order(text), strict=True).numel() == len(
        to_display_order(text)
    )


@pytest.mark.parametrize(
    ("checkpoint_order", "configured_order"),
    [("logical", "display"), ("display", "logical")],
)
def test_finetune_warns_on_text_order_mismatch(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    checkpoint_order: str,
    configured_order: str,
) -> None:
    checkpoint = tmp_path / "base.pt"
    _save_tiny_checkpoint(checkpoint, ["", "a", "b"], text_order=checkpoint_order)
    samples = [LineSample(image_path=tmp_path / "line.png", text="ab", language="unknown")]

    with caplog.at_level(logging.WARNING, logger="src.models.bibocr.trainer"):
        _, codec = _initial_model(
            samples,
            _settings(mode="finetune", checkpoint=checkpoint, text_order=configured_order),
        )

    assert codec.text_order == configured_order
    assert any(
        "text_order" in record.getMessage() and checkpoint_order in record.getMessage()
        for record in caplog.records
    )


def test_finetune_does_not_warn_when_text_order_matches(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    checkpoint = tmp_path / "base.pt"
    _save_tiny_checkpoint(checkpoint, ["", "a", "b"], text_order="display")
    samples = [LineSample(image_path=tmp_path / "line.png", text="ab", language="unknown")]

    with caplog.at_level(logging.WARNING, logger="src.models.bibocr.trainer"):
        _, codec = _initial_model(
            samples,
            _settings(mode="finetune", checkpoint=checkpoint, text_order="display"),
        )

    assert codec.text_order == "display"
    assert not caplog.records


def _write_resume_dir(
    checkpoint_dir: Path, *, line_height: int = LINE_HEIGHT, text_order: str = "logical"
) -> None:
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "trainer_state.json").write_text("{}", encoding="utf-8")
    (checkpoint_dir / "bibocr_metadata.json").write_text(
        json.dumps(
            {
                "charset": ["", "a", "b"],
                "line_height": line_height,
                "temperature": -1.0,
                "lstm_layers": 1,
                TEXT_ORDER_KEY: text_order,
            }
        ),
        encoding="utf-8",
    )


def test_resume_warns_on_text_order_mismatch_and_keeps_checkpoint_order(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    checkpoint_dir = tmp_path / "checkpoint-10"
    _write_resume_dir(checkpoint_dir, line_height=LINE_HEIGHT, text_order="logical")
    samples = [LineSample(image_path=tmp_path / "line.png", text="ab", language="unknown")]

    with caplog.at_level(logging.WARNING, logger="src.models.bibocr.trainer"):
        _, codec = _initial_model(
            samples,
            _settings(mode="train", checkpoint=checkpoint_dir, text_order="display"),
        )

    assert codec.text_order == "logical"
    assert any(
        "Resuming checkpoint" in record.getMessage() and "logical" in record.getMessage()
        for record in caplog.records
    )


def test_resume_rejects_mismatched_line_height(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoint-10"
    _write_resume_dir(checkpoint_dir, line_height=LINE_HEIGHT, text_order="display")
    samples = [LineSample(image_path=tmp_path / "line.png", text="ab", language="unknown")]

    with pytest.raises(ValueError, match="line height"):
        _initial_model(
            samples,
            _settings(
                mode="train",
                checkpoint=checkpoint_dir,
                line_height=LINE_HEIGHT + 16,
                text_order="display",
            ),
        )
