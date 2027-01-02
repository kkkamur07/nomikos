"""Checkpoint evaluation helpers for the canonical PyTorch Bibocr workflow."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .checkpoint import load_bibocr_checkpoint
from .codec import CharacterCodec
from .data import BibocrLineDataset, bibocr_worker_init_fn, collate_ctc
from .trainer import evaluate_model


def evaluate_checkpoint(
    checkpoint: Path,
    data_root: Path,
    *,
    split: str,
    batch_size: int,
    workers: int,
    device: str,
) -> dict[str, float]:
    """Evaluate a saved checkpoint against one dataset split."""
    model, metadata = load_bibocr_checkpoint(checkpoint)
    codec = CharacterCodec(metadata.charset, metadata.text_order)
    # Lenient target encoding: characters outside the training codec cannot be
    # predicted and are already scored as errors by the string-level metrics;
    # they must not crash the evaluation (e.g. 2 rare polytonic Greek letters
    # that occur only in the pretraining test split).
    dataset = BibocrLineDataset(
        data_root,
        split,
        codec,
        metadata.line_height,
        strict_encoding=False,
        center_normalization=metadata.center_normalization,
    )
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_ctc,
        pin_memory=torch_device.type == "cuda",
        worker_init_fn=bibocr_worker_init_fn if workers > 0 else None,
    )
    return evaluate_model(model.to(torch_device), loader, codec, torch_device, nn.CTCLoss(blank=0))
