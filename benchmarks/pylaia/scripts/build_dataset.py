#!/usr/bin/env python3
"""Lay out the benchmark datasets for PyLaia. Run it with the pylaia venv.

Usage: build_dataset.py [lang ...]   (default: all five)

The kraken builder, whose code is reused, writes runs/<lang>/data/<split>/
<stem>.jpg (symlink), <stem>.gt.txt and runs/<lang>/data/test_refs.tsv. This
script adds PyLaia's own files to runs/<lang>/data:
  syms.txt                    symbol table, <ctc> is 0, <space> is the space
  train.table, val.table      "<split>/<stem> s y m b o l s", one line each
  test.list                   test image ids
One symbol is one code point of the NFC text in display order.
"""
import argparse
import importlib.util
import sys
import unicodedata
from pathlib import Path

from bidi.algorithm import get_display

HERE = Path(__file__).resolve()
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "kraken_build_dataset", HERE.parents[2] / "kraken" / "scripts" / "build_dataset.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
builder.RUNS = HERE.parents[1] / "runs"

CTC, SPACE = "<ctc>", "<space>"


def to_symbols(text):
    """NFC text in display order (as read left to right on the page), one
    symbol per code point. Left-to-right lines are not reordered."""
    symbols = []
    for char in get_display(unicodedata.normalize("NFC", text), base_dir=None):
        if char == " ":
            symbols.append(SPACE)
        elif char.isspace():
            raise ValueError(f"unexpected white space U+{ord(char):04X} in {text!r}")
        else:
            symbols.append(char)
    return symbols


def build(lang):
    builder.build(lang)
    data = builder.RUNS / lang / "data"
    known = {}
    for split in ("train", "val", "test"):
        ids, rows = [], []
        for path in (data / f"{split}.txt").read_text(encoding="utf-8").split("\n"):
            if not path:
                continue
            image = Path(path)
            image_id = f"{split}/{image.stem}"
            if any(c.isspace() for c in image_id):
                raise ValueError(f"white space in image id {image_id!r}")
            symbols = to_symbols(image.with_suffix(".gt.txt").read_bytes().decode("utf-8"))
            if not symbols:
                raise ValueError(f"empty text for {image_id}")
            ids.append(image_id)
            rows.append(f"{image_id} {' '.join(symbols)}")
            known.setdefault(split, set()).update(symbols)
        if split == "test":
            builder.write(data / "test.list", "\n".join(ids) + "\n")
        else:
            builder.write(data / f"{split}.table", "\n".join(rows) + "\n")
    # PyLaia needs an entry for every symbol it reads, so the validation symbols
    # are in the table too. Symbols found only in the test set are not.
    table = [CTC, SPACE] + sorted((known["train"] | known["val"]) - {SPACE})
    builder.write(data / "syms.txt", "".join(f"{s} {i}\n" for i, s in enumerate(table)))
    names = lambda symbols: " ".join(f"U+{ord(s):04X}" for s in sorted(symbols)) or "none"
    print(f"{lang:12s} {len(table)} symbols with {CTC}; only in val: {names(known['val'] - known['train'])}; "
          f"only in test, never predicted: {names(known['test'] - set(table))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("langs", nargs="*", metavar="lang", help=", ".join(builder.DATASETS))
    args = parser.parse_args()
    for lang in args.langs or builder.DATASETS:
        if lang not in builder.DATASETS:
            parser.error(f"unknown dataset {lang}")
        build(lang)
