#!/usr/bin/env python3
"""Lay out the benchmark datasets for calamari-train.

Usage: build_dataset.py [lang ...]   (default: all five)

Writes the same layout as the kraken builder, whose code it reuses:
runs/<lang>/data/<split>/<stem>.jpg (symlink) and <stem>.gt.txt, plus
runs/<lang>/data/test_refs.tsv. Calamari, like kraken, cuts file names at the
first dot, so the replacement of dots by underscores is needed here too.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "kraken_build_dataset", HERE.parents[2] / "kraken" / "scripts" / "build_dataset.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
builder.RUNS = HERE.parents[1] / "runs"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("langs", nargs="*", metavar="lang", help=", ".join(builder.DATASETS))
    args = parser.parse_args()
    for lang in args.langs or builder.DATASETS:
        if lang not in builder.DATASETS:
            parser.error(f"unknown dataset {lang}")
        builder.build(lang)
