"""Hydra configuration composition and safe defaults for BibOCR training."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from src.train.bibocr import _training_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
BIBOCR_CONFIG_DIR = REPO_ROOT / "config" / "bibocr"


def _shipped_data_overrides() -> list[str]:
    data_dir = BIBOCR_CONFIG_DIR / "data"
    return sorted(
        path.relative_to(data_dir).with_suffix("").as_posix()
        for path in data_dir.rglob("*.yaml")
    )


def test_default_hydra_config_composes_out_of_the_box() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(BIBOCR_CONFIG_DIR)):
        cfg = compose(config_name="configs")

    assert cfg.data.dir == "data/processed/coptic/finetuning"
    assert cfg.data.train_split == "train"
    assert cfg.data.validation_split == "val"
    assert cfg.data.test_split == "test"
    assert cfg.data.text_order == "display"
    assert cfg.output.root == "var/runs/bibocr"
    assert cfg.evaluation.checkpoint == "var/runs/bibocr/best.pt"
    assert cfg.evaluation.split == "test"

    settings = _training_settings(cfg, checkpoint=None)
    assert settings.text_order == "display"
    assert settings.line_height == 48


def test_shipped_data_configs_include_expected_finetuning_and_pretraining() -> None:
    overrides = set(_shipped_data_overrides())
    expected = {
        "finetuning/coptic",
        "finetuning/greek",
        "finetuning/armenian",
        "finetuning/west_syriac",
        "finetuning/east_syriac",
        "pretraining/coptic",
        "pretraining/greek",
        "pretraining/armenian",
        "pretraining/west_syriac",
        "pretraining/east_syriac",
        "pretraining/combined",
    }
    assert expected.issubset(overrides)


@pytest.mark.parametrize("data_override", _shipped_data_overrides())
def test_every_shipped_data_config_composes_and_builds_settings(data_override: str) -> None:
    training_override = "finetuning" if data_override.startswith("finetuning/") else "pretraining"
    with initialize_config_dir(version_base=None, config_dir=str(BIBOCR_CONFIG_DIR)):
        cfg = compose(
            config_name="configs",
            overrides=[f"data={data_override}", f"training={training_override}"],
        )

    assert cfg.data.text_order == "display"
    assert not Path(cfg.data.dir).is_absolute()
    assert cfg.data.train_split == "train"
    assert cfg.data.validation_split == "val"
    assert cfg.data.test_split == "test"
    assert cfg.output.root == "var/runs/bibocr"
    assert cfg.evaluation.split == cfg.data.test_split

    settings = _training_settings(cfg, checkpoint=None)
    assert settings.text_order == "display"
    assert settings.mode == ("finetune" if training_override == "finetuning" else "train")


def test_training_settings_defaults_text_order_when_absent_in_struct_config() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(BIBOCR_CONFIG_DIR)):
        cfg = compose(config_name="configs")

    with open_dict(cfg):
        del cfg.data["text_order"]
    OmegaConf.set_struct(cfg, True)

    assert "text_order" not in cfg.data
    settings = _training_settings(cfg, checkpoint=None)
    assert settings.text_order == "display"


def test_training_settings_respects_logical_text_order_override() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(BIBOCR_CONFIG_DIR)):
        cfg = compose(config_name="configs", overrides=["data.text_order=logical"])

    settings = _training_settings(cfg, checkpoint=None)
    assert settings.text_order == "logical"


def test_training_settings_speedups_default_false_and_respect_overrides() -> None:
    with initialize_config_dir(version_base=None, config_dir=str(BIBOCR_CONFIG_DIR)):
        default_cfg = compose(config_name="configs")
        enabled_cfg = compose(
            config_name="configs",
            overrides=[
                "training.amp_bf16=true",
                "training.torch_compile=true",
                "training.cache_images_in_ram=true",
            ],
        )

    default_settings = _training_settings(default_cfg, checkpoint=None)
    assert default_settings.amp_bf16 is False
    assert default_settings.torch_compile is False
    assert default_settings.cache_images_in_ram is False

    enabled_settings = _training_settings(enabled_cfg, checkpoint=None)
    assert enabled_settings.amp_bf16 is True
    assert enabled_settings.torch_compile is True
    assert enabled_settings.cache_images_in_ram is True
