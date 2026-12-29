"""Inference adapter for canonical PyTorch Bibocr checkpoints."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch

from ..models.bibocr.centernorm import load_line_image_centernorm
from ..models.bibocr.checkpoint import load_bibocr_checkpoint
from ..models.bibocr.codec import CharacterCodec


class BibocrPredictor:
    """Run one canonical PyTorch Bibocr checkpoint on line image files."""

    def __init__(self, checkpoints: Sequence[str | Path]) -> None:
        if len(checkpoints) != 1:
            raise ValueError("PyTorch Bibocr prediction currently supports exactly one checkpoint.")
        self._model, metadata = load_bibocr_checkpoint(
            Path(checkpoints[0]).expanduser().resolve()
        )
        self._codec = CharacterCodec(metadata.charset, metadata.text_order)
        self._line_height = metadata.line_height

    def predict_files(self, images: Sequence[str | Path], *, output_dir: str | Path) -> None:
        """Write one prediction per input image to ``output_dir``."""
        destination = Path(output_dir).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        for image_path in images:
            path = Path(image_path).expanduser().resolve()
            image = _load_image(path, self._line_height)
            with torch.no_grad():
                output = self._model(image, torch.tensor([image.shape[1]]))
            text = self._codec.decode_logits(output["logits"], output["out_len"])[0]
            (destination / f"{path.stem}.txt").write_text(text, encoding="utf-8")


def _load_image(path: Path, line_height: int) -> torch.Tensor:
    return load_line_image_centernorm(path, line_height).unsqueeze(0)
