#!/usr/bin/env python3
"""Recognise the test lines of one dataset with PaddleOCR's tools/infer_rec.py
and score them.

Usage: predict.py <lang> <checkpoint> [--run-dir runs/<lang>] [--gpu 0]

<checkpoint> is checkpoints/best_accuracy, with or without .pdparams. The run
folder must hold the config.yml of the training. Writes predictions/test.txt
(PaddleOCR's output: path, text in display order, confidence),
predictions_test.tsv (image, reference, hypothesis, both in logical order) and
metrics_test.json to the run folder.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from bidi.algorithm import get_display

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT.parent / "common" / "score.py"


def to_logical(text):
    """Undo the reordering of build_dataset.py. get_display is its own inverse
    here and leaves left-to-right lines unchanged."""
    return get_display(text, base_dir=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lang")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path, help="default runs/<lang>")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    data = ROOT / "runs" / args.lang / "data"
    run = (args.run_dir or ROOT / "runs" / args.lang).resolve()
    raw = run / "predictions" / "test.txt"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.unlink(missing_ok=True)  # never score leftovers of an earlier model
    checkpoint = args.checkpoint.resolve()
    if checkpoint.suffix == ".pdparams":
        checkpoint = checkpoint.with_suffix("")
    subprocess.run([sys.executable, str(ROOT / "PaddleOCR/tools/infer_rec.py"),  # noqa: S603 - local PaddleOCR CLI
                    "-c", str(run / "config.yml"), "-o",
                    f"Global.pretrained_model={checkpoint}",
                    f"Global.infer_img={data / 'test'}",
                    f"Global.save_res_path={raw}"],
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu, "PYTHONUTF8": "1"},
                   stdout=subprocess.DEVNULL, check=True)

    hypotheses = {}
    for line in filter(None, raw.read_text(encoding="utf-8").split("\n")):
        path, text, _ = line.split("\t")
        hypotheses[Path(path).name] = to_logical(text) if text else ""

    rows, missing = [], []
    for row in filter(None, (data / "test_refs.tsv").read_text(encoding="utf-8").split("\n")):
        path, reference = row.split("\t")
        name = Path(path).name
        if name not in hypotheses:
            missing.append(path)
        rows.append(f"{path}\t{reference}\t{hypotheses.get(name, '')}")
    if len(missing) == len(rows):
        sys.exit("infer_rec.py wrote no predictions")
    if missing:
        print(f"WARNING: {len(missing)} lines without prediction, scored as empty:", *missing, sep="\n  ")
    empty = sum(row.endswith("\t") for row in rows)
    print(f"{empty} of {len(rows)} predictions are empty")
    out = run / "predictions_test.tsv"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    sys.stdout.flush()
    subprocess.run([sys.executable, str(SCORER), str(out), "--out", str(run / "metrics_test.json")], check=True)  # noqa: S603 - local scorer script


if __name__ == "__main__":
    main()
