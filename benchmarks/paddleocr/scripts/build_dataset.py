#!/usr/bin/env python3
"""Lay out the benchmark datasets for PaddleOCR. Run it with the paddleocr venv.

Usage: build_dataset.py [lang ...]   (default: all five)

The kraken builder, whose code is reused, writes runs/<lang>/data/<split>/
<stem>.jpg (symlink), <stem>.gt.txt and runs/<lang>/data/test_refs.tsv. This
script adds PaddleOCR's own files to runs/<lang>/data:
  train_list.txt, val_list.txt   "<split>/<stem>.jpg<TAB>text"
  dict.txt                       one character per line, without the space
  stats.json                     line counts, text lengths and aspect ratios
Labels are NFC text in display order, one class per code point.
"""
import argparse
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
from bidi.algorithm import get_display
from PIL import Image

HERE = Path(__file__).resolve()
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "kraken_build_dataset", HERE.parents[2] / "kraken" / "scripts" / "build_dataset.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
builder.RUNS = HERE.parents[1] / "runs"


def to_display(text):
    """NFC text as it reads left to right on the page. Left-to-right lines are
    not reordered."""
    return get_display(unicodedata.normalize("NFC", text), base_dir=None)


def build(lang):
    builder.build(lang)
    data = builder.RUNS / lang / "data"
    known, stats, broken = {}, {}, 0
    for split in ("train", "val", "test"):
        rows, lengths, steps, ratios = [], [], [], []
        known[split] = set()
        for path in filter(None, (data / f"{split}.txt").read_text(encoding="utf-8").split("\n")):
            image = Path(path)
            logical = unicodedata.normalize("NFC", image.with_suffix(".gt.txt").read_bytes().decode("utf-8"))
            text = to_display(logical)
            if not text or any(c.isspace() and c != " " for c in text):
                raise ValueError(f"empty text or unexpected white space for {image}: {text!r}")
            broken += get_display(text, base_dir=None) != logical
            rows.append(f"{split}/{image.name}\t{text}")
            known[split].update(text)
            lengths.append(len(text))
            # CTC needs one more output step for every doubled character
            steps.append(len(text) + sum(a == b for a, b in zip(text, text[1:], strict=False)))
            with Image.open(image) as im:
                ratios.append(im.width / im.height)
        if split != "test":
            builder.write(data / f"{split}_list.txt", "\n".join(rows) + "\n")
        stats[split] = {
            "lines": len(rows),
            "max_text_length": max(lengths),
            "max_ctc_steps": max(steps),
            "aspect_ratio_p50": round(float(np.percentile(ratios, 50)), 3),
            "aspect_ratio_p95": round(float(np.percentile(ratios, 95)), 3),
            "aspect_ratio_max": round(max(ratios), 3),
        }
    # Characters found only in the test set are not in the dictionary
    chars = sorted((known["train"] | known["val"]) - {" "})
    builder.write(data / "dict.txt", "".join(f"{c}\n" for c in chars))
    stats["classes"] = len(chars) + 2  # blank and space
    builder.write(data / "stats.json", json.dumps(stats, indent=2) + "\n")
    names = lambda s: " ".join(f"U+{ord(c):04X}" for c in sorted(s)) or "none"
    print(f"{lang:12s} {stats['classes']} classes with blank and space; "
          f"only in val: {names(known['val'] - known['train'])}; "
          f"only in test, never predicted: {names(known['test'] - set(chars) - {' '})}; "
          f"{broken} lines do not survive the display order round trip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("langs", nargs="*", metavar="lang", help=", ".join(builder.DATASETS))
    args = parser.parse_args()
    for lang in args.langs or builder.DATASETS:
        if lang not in builder.DATASETS:
            parser.error(f"unknown dataset {lang}")
        build(lang)
