#!/usr/bin/env python3
"""Recognise the test lines of one dataset with a kraken model and score them.

Usage: predict.py <lang> <model_path> [--out predictions.tsv] [--device cuda:0]

Writes a TSV (image, reference, hypothesis) and a metrics JSON next to it.
"""
import argparse
import logging
import subprocess
import sys
import warnings
from pathlib import Path

from kraken.containers import BBoxLine, Segmentation
from kraken.lib.models import TorchSeqRecognizer
from kraken.models import load_models
from kraken.rpred import rpred
from PIL import Image

warnings.filterwarnings("ignore", category=DeprecationWarning)
# The pretrained model is tagged "baselines" while line crops are "bbox". For
# this 3-channel model both types get the same scaling, so drop the per-line
# warning about it.
logging.getLogger("kraken.rpred").addFilter(lambda r: "segmentation types" not in r.getMessage())

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT.parent / "common" / "score.py"


def load_recognizer(path, device):
    # kraken.lib.models.load_any only reads CoreML files. The registry loader
    # reads safetensors, and the result fits the recognizer rpred expects.
    models = load_models(path, tasks=["recognition"])
    if len(models) != 1:
        sys.exit(f"{path}: expected one recognition model, found {len(models)}")
    return TorchSeqRecognizer(models[0], device=device)


def recognise(net, path, pad):
    image = Image.open(path).convert("RGB")
    line = BBoxLine(id="line", bbox=(0, 0, image.width, image.height))
    seg = Segmentation(type="bbox", imagename=str(path), text_direction="horizontal-lr",
                       script_detection=False, lines=[line])
    # default bidi_reordering: the network emits display order, records come
    # back in logical order
    return next(rpred(net, image, seg, pad=pad)).prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lang")
    parser.add_argument("model")
    parser.add_argument("--out", type=Path, help="default runs/<lang>/predictions_test.tsv")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pad", type=int, default=16)
    args = parser.parse_args()

    run = ROOT / "runs" / args.lang
    out = args.out or run / "predictions_test.tsv"
    # predictions_test.tsv -> metrics_test.json
    metrics = out.with_name(out.stem.replace("predictions", "metrics") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)

    net = load_recognizer(args.model, args.device)
    refs = (run / "data" / "test_refs.tsv").read_text(encoding="utf-8").split("\n")
    rows = []
    for row in filter(None, refs):
        path, reference = row.split("\t")
        hypothesis = recognise(net, path, args.pad)
        hypothesis = hypothesis.replace("\t", " ").replace("\n", " ").replace("\r", " ")
        rows.append(f"{path}\t{reference}\t{hypothesis}")
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(SCORER), str(out), "--out", str(metrics)], check=True)  # noqa: S603 - local scorer script


if __name__ == "__main__":
    main()
