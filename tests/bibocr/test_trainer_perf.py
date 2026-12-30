"""Regression tests for BibOCR trainer step gating, center_normalization flag, and 'all' aug tier."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch
from transformers import TrainingArguments

from src.augmentation.augmentation import build_variant_plan
from src.models.bibocr.arch import Resnet60SlimModel
from src.models.bibocr.checkpoint import load_bibocr_checkpoint, save_bibocr_checkpoint
from src.models.bibocr.codec import CharacterCodec
from src.models.bibocr.config import default_model_config
from src.models.bibocr.trainer import BibocrTrainer, ExponentialMovingAverage


def test_compute_loss_decodes_only_on_logging_steps(tmp_path: Path) -> None:
    codec = CharacterCodec(("", "a", "b", "c"), text_order="logical")
    cfg = default_model_config(classes=len(codec.charset), lstm_layers=2, dropout_rate=0.3)
    model = Resnet60SlimModel(cfg)
    image = torch.zeros((2, 32, 48, 1), dtype=torch.float32)
    image_lengths = torch.tensor([32, 32], dtype=torch.long)
    model(image, image_lengths=image_lengths)  # materialize lazy layers
    ema = ExponentialMovingAverage(model, decay=0.99)
    args = TrainingArguments(
        output_dir=str(tmp_path),
        logging_steps=10,
        use_cpu=True,
        report_to=[],
    )
    trainer = BibocrTrainer(
        model=model,
        args=args,
        codec=codec,
        ema=ema,
        line_height=48,
        temperature=-1.0,
        language_eval_datasets={},
    )
    batch = {
        "image": image,
        "image_lengths": image_lengths,
        "targets": torch.tensor([1, 2, 1, 3], dtype=torch.long),
        "target_lengths": torch.tensor([2, 2], dtype=torch.long),
        "texts": ["ab", "ac"],
    }
    model.train()
    with patch.object(
        CharacterCodec, "decode_logits", autospec=True, side_effect=CharacterCodec.decode_logits
    ) as spy:
        for step in range(20):
            trainer.state.global_step = step
            trainer.compute_loss(model, batch)
        # Only steps 9 (global_step+1 == 10) and 19 (global_step+1 == 20) should decode.
        assert spy.call_count == 2
        assert trainer.latest_train_text_metrics is not None


def test_checkpoint_roundtrips_center_normalization_flag(tmp_path: Path) -> None:
    codec = CharacterCodec(("", "a", "b"), text_order="display")
    cfg = default_model_config(classes=len(codec.charset), lstm_layers=2, dropout_rate=0.3)
    model = Resnet60SlimModel(cfg)
    model(torch.zeros((1, 16, 48, 1), dtype=torch.float32), image_lengths=torch.tensor([16]))
    ckpt = tmp_path / "best.pt"
    save_bibocr_checkpoint(
        ckpt,
        model,
        charset=codec.charset,
        line_height=48,
        text_order="display",
        center_normalization=False,
    )
    _, meta = load_bibocr_checkpoint(ckpt)
    assert meta.center_normalization is False
    assert meta.text_order == "display"


def test_all_augmentation_tier_builds_five_copies() -> None:
    plan = build_variant_plan({"all": 5})
    assert plan == (("all", 3),) * 5
