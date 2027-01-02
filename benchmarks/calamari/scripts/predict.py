#!/usr/bin/env python3
"""Recognise the test lines of one dataset with calamari-predict and score them.

Usage: predict.py <lang> <checkpoint> [--run-dir runs/<lang>] [--gpu 1]

<checkpoint> is the best.ckpt folder that training writes. Writes
predictions/<stem>.pred.txt, predictions_test.tsv (image, reference,
hypothesis) and metrics_test.json to the run folder.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT.parent / "common" / "score.py"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")  # hide the info messages of TensorFlow


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lang")
    parser.add_argument("checkpoint")
    parser.add_argument("--run-dir", type=Path, help="default runs/<lang>")
    parser.add_argument("--gpu", default="1")
    args = parser.parse_args()

    data = ROOT / "runs" / args.lang / "data"
    run = (args.run_dir or ROOT / "runs" / args.lang).resolve()
    pred_dir = run / "predictions"
    if pred_dir.exists():  # never score leftovers of an earlier model
        shutil.rmtree(pred_dir)
    pred_dir.mkdir(parents=True)

    subprocess.run([str(ROOT / ".venv/bin/calamari-predict"),  # noqa: S603 - local venv CLI
                    "--checkpoint", str(Path(args.checkpoint).resolve()),
                    "--data.images", str(data / "test" / "*.jpg"),
                    "--output_dir", str(pred_dir),
                    "--predictor.device.gpus", args.gpu,
                    "--predictor.progress_bar", "False", "--verbose", "False"], check=True)

    rows, missing = [], []
    for row in filter(None, (data / "test_refs.tsv").read_text(encoding="utf-8").split("\n")):
        path, reference = row.split("\t")
        pred = pred_dir / f"{Path(path).stem}.pred.txt"
        # Calamari drops lines it considers invalid; they count as empty output
        hypothesis = pred.read_text(encoding="utf-8") if pred.exists() else ""
        if not pred.exists():
            missing.append(path)
        hypothesis = hypothesis.replace("\t", " ").replace("\n", " ").replace("\r", " ")
        rows.append(f"{path}\t{reference}\t{hypothesis}")
    if len(missing) == len(rows):
        sys.exit("calamari-predict wrote no predictions")
    if missing:
        print(f"WARNING: {len(missing)} lines without prediction, scored as empty:", *missing, sep="\n  ")
    out = run / "predictions_test.tsv"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(SCORER), str(out), "--out", str(run / "metrics_test.json")], check=True)  # noqa: S603 - local scorer script


if __name__ == "__main__":
    main()
