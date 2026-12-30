"""Build a portable best.pt from a Hugging Face Trainer checkpoint directory.

The pretraining runs only write best.pt when they finish. To start finetuning
from an interim checkpoint, this script takes the EMA weights the trainer
saved beside the checkpoint (bibocr_ema.pt, the weights that produced the
logged validation CER) and the codec metadata (bibocr_metadata.json), and
writes them in the same ``bibocr-pytorch-v1`` format as the trainer's final
best.pt (see save_bibocr_checkpoint in src/models/bibocr/checkpoint.py).

    .venv/bin/python scripts/bibocr/arch_bs16/make_interim_best.py \
        --arch slim --checkpoint-dir <checkpoint-NNN> --out <dir>/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.bibocr.arch import apply as apply_arch  # noqa: E402
from src.models.bibocr.checkpoint import load_bibocr_checkpoint  # noqa: E402
from src.models.bibocr.textorder import TEXT_ORDER_KEY  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=["slim", "base"])
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    apply_arch(args.arch)
    metadata = json.loads((args.checkpoint_dir / "bibocr_metadata.json").read_text("utf-8"))
    charset = list(metadata["charset"])
    if not charset or charset[0] != "":
        raise ValueError("charset must reserve index zero for the CTC blank")
    state = torch.load(args.checkpoint_dir / "bibocr_ema.pt", map_location="cpu", weights_only=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "bibocr-pytorch-v1",
            "classes": len(charset),
            "line_height": int(metadata["line_height"]),
            "charset": charset,
            "blank_index": 0,
            "temperature": float(metadata["temperature"]),
            "lstm_layers": int(metadata["lstm_layers"]),
            TEXT_ORDER_KEY: metadata.get(TEXT_ORDER_KEY, "logical"),
            "state_dict": state,
        },
        args.out,
    )
    model, meta = load_bibocr_checkpoint(args.out)
    params = sum(p.numel() for p in model.parameters())
    trainer_state = json.loads((args.checkpoint_dir / "trainer_state.json").read_text("utf-8"))
    evals = [e for e in trainer_state["log_history"] if "eval_cer" in e]
    best = min(evals, key=lambda e: e["eval_cer"])
    print(
        f"wrote {args.out}: arch {args.arch}, {params/1e6:.2f}M params, classes {meta.classes}, "
        f"text_order {meta.text_order}, from epoch {trainer_state['epoch']:.0f}, "
        f"logged val CER {best['eval_cer']:.4f} at epoch {best['epoch']:.0f}"
    )


if __name__ == "__main__":
    main()
