#!/usr/bin/env python3
"""Lay out the benchmark datasets for `ketos train -f path`.

Usage: build_dataset.py [lang ...]   (default: all five)

Writes runs/<lang>/data/<split>/<stem>.jpg (symlink) and <stem>.gt.txt (raw
text), runs/<lang>/data/<split>.txt (image paths) and test_refs.tsv.
Safe to rerun: files are rewritten only when their content changes, and
entries no longer in the manifest are removed.
"""
import argparse
from pathlib import Path

DATA_ROOT = Path("/home/ra48vol/extra/data/processed")
RUNS = Path(__file__).resolve().parents[1] / "runs"
DATASETS = {
    "coptic": "coptic/finetuning",
    "armenian": "armenian/finetuning",
    "greek": "greek/finetuning",
    "east_syriac": "syriac/east_syriac/finetuning",
    "west_syriac": "syriac/west_syriac/finetuning",
}


def write(path, text):
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def build(lang):
    source = DATA_ROOT / DATASETS[lang]
    data = RUNS / lang / "data"
    for split in ("train", "val", "test"):
        out = data / split
        out.mkdir(parents=True, exist_ok=True)
        images, refs, keep = [], [], set()
        manifest = (source / f"gt_{split}.txt").read_text(encoding="utf-8")
        for line in manifest.split("\n"):
            if not line:
                continue
            name, text = line.split("\t")
            image = source / "image" / name
            if not image.is_file():
                raise FileNotFoundError(image)
            stem = Path(name).stem
            # kraken cuts the name at the first dot when it looks for the
            # .gt.txt file, so dots inside a stem must not reach it
            stem = stem.replace(".", "_")
            link, gt = out / f"{stem}.jpg", out / f"{stem}.gt.txt"
            if link.name in keep:
                raise ValueError(f"{lang}/{split}: duplicate stem {stem}")
            keep.update((link.name, gt.name))
            if not (link.is_symlink() and link.readlink() == image):
                link.unlink(missing_ok=True)
                link.symlink_to(image)
            write(gt, text)
            images.append(str(link))
            refs.append(f"{link}\t{text}")
        for stale in out.iterdir():
            if stale.name not in keep:
                stale.unlink()
        write(data / f"{split}.txt", "\n".join(images) + "\n")
        if split == "test":
            write(data / "test_refs.tsv", "\n".join(refs) + "\n")
        print(f"{lang:12s} {split:5s} {len(images)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("langs", nargs="*", metavar="lang", help=", ".join(DATASETS))
    args = parser.parse_args()
    for lang in args.langs or DATASETS:
        if lang not in DATASETS:
            parser.error(f"unknown dataset {lang}")
        build(lang)
