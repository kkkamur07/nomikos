#!/usr/bin/env python3
"""Recognise the test lines of one dataset with pylaia-htr-decode-ctc and score them.

Usage: predict.py <lang> <checkpoint> [--run-dir runs/<lang>] [--gpu 1]

<checkpoint> is the best.ckpt that train.sh links. The folder it is in must
hold the model file. Writes predictions/test.txt (PyLaia's output: image id and
symbols in display order), predictions_test.tsv (image, reference, hypothesis,
both in logical order) and metrics_test.json to the run folder.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from bidi.algorithm import get_display

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT.parent / "common" / "score.py"


def to_text(symbols):
    """Symbols in display order to text in logical order. get_display is its
    own inverse here and leaves left-to-right lines unchanged."""
    return get_display("".join(" " if s == "<space>" else s for s in symbols), base_dir=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lang")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path, help="default runs/<lang>")
    parser.add_argument("--gpu", default="1")
    args = parser.parse_args()

    data = ROOT / "runs" / args.lang / "data"
    run = (args.run_dir or ROOT / "runs" / args.lang).resolve()
    raw = run / "predictions" / "test.txt"
    raw.parent.mkdir(parents=True, exist_ok=True)
    num_workers = os.environ.get("NUM_WORKERS", "4")
    with raw.open("wb") as f:
        subprocess.run([str(ROOT / ".venv/bin/pylaia-htr-decode-ctc"),  # noqa: S603 - local venv CLI
                        str(data / "syms.txt"), str(data / "test.list"),
                        "--img_dirs", f"[{data}]",
                        "--common.train_path", str(args.checkpoint.parent.resolve()),
                        "--common.checkpoint", str(args.checkpoint.resolve()),
                        "--data.num_workers", num_workers,
                        "--trainer.gpus", "1", "--trainer.progress_bar_refresh_rate", "0"],
                       env={
                           **os.environ,
                           "CUDA_VISIBLE_DEVICES": args.gpu,
                           "PYTHONUTF8": "1",
                           "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1"),
                           "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "1"),
                           "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
                       },
                       stdout=f, check=True)

    wanted = set(filter(None, (data / "test.list").read_text(encoding="utf-8").split("\n")))
    hypotheses = {}
    for line in raw.read_text(encoding="utf-8").split("\n"):
        image_id, *symbols = line.split(" ")
        if image_id in wanted:  # Lightning prints a few status lines as well
            hypotheses[image_id] = to_text(filter(None, symbols))

    rows, missing = [], []
    for row in filter(None, (data / "test_refs.tsv").read_text(encoding="utf-8").split("\n")):
        path, reference = row.split("\t")
        image_id = f"test/{Path(path).stem}"
        if image_id not in hypotheses:
            missing.append(path)
        rows.append(f"{path}\t{reference}\t{hypotheses.get(image_id, '')}")
    if len(missing) == len(rows):
        sys.exit("pylaia-htr-decode-ctc wrote no predictions")
    if missing:
        print(f"WARNING: {len(missing)} lines without prediction, scored as empty:", *missing, sep="\n  ")
    out = run / "predictions_test.tsv"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    sys.stdout.flush()
    subprocess.run([sys.executable, str(SCORER), str(out), "--out", str(run / "metrics_test.json")], check=True)  # noqa: S603 - local scorer script


if __name__ == "__main__":
    main()
