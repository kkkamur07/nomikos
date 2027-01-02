"""Normalize E-Rhetoric (Vat. gr. 2228) PAGE-XML transcriptions.

Applies exactly the Greek finetuning GT pipeline, then one E-Rhetoric-only step:

1. ``greek.normalize_greek_gt`` (Latin lookalikes, stigma, raised dots,
   high commas, ticks, four dots, question mark, colon, dashes).
2. ``greek.normalize_text`` (NFC, then the generic ``EDITORIAL_RULES``),
   as ``resplit.py`` does for the Greek finetuning manifests.
3. Optional (``--drop-diaeresis``, off by default): drop U+0308 on
   iota/upsilon (ϊ→ι, ϋ→υ, ΐ→ί, ΰ→ύ). The scribes write these dots and
   E-Rhetoric keeps them; Grec 1360 omits them, so this only matters if the
   two are mixed before Grec 1360 is corrected.

Phil. gr. 130 (also in the E-Rhetoric release) was removed from the dataset:
8 of its 18 pages have no image and its GT expands abbreviations ~2.8x
beyond the ink.

Output: one TSV row per text line with split, page, line id, raw and
normalized text. With ``--extract-to DIR`` the lines are also cut into
``DIR/image`` and written as ``DIR/gt_{train,val,test}.txt`` (the processed/
manifest format). Crops follow the Grec 1360 style: polygon bounding box,
outside the polygon filled white. The page JPEGs are BAV web copies scaled
~0.714 from the PAGE-XML size with a banner at the bottom, so coordinates are
scaled by the width ratio on both axes. No watermark cleanup is applied.

    uv run python -m src.preprocessing_data.erhetoric --root dataset \
        --images images --extract-to processed/greek/finetuning
"""

from __future__ import annotations

import argparse
import csv
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

try:
    from .greek import normalize_greek_gt, normalize_text
except ImportError:  # run as a script
    from greek import normalize_greek_gt, normalize_text

COMBINING_DIAERESIS = "̈"
DIAERESIS_BASES = set("ιυΙΥ")
SPLIT_FILES = {"train": "train_htr.csv", "val": "val_shared.csv", "test": "test_htr.csv"}


def drop_iota_upsilon_diaeresis(text: str) -> str:
    """Remove U+0308 from iota/upsilon clusters only; return NFC."""
    out: list[str] = []
    base = ""
    for char in unicodedata.normalize("NFD", text):
        if unicodedata.combining(char):
            if char == COMBINING_DIAERESIS and base in DIAERESIS_BASES:
                continue
        else:
            base = char
        out.append(char)
    return unicodedata.normalize("NFC", "".join(out))


def normalize_erhetoric(text: str, drop_diaeresis: bool = False) -> str:
    text = normalize_text(normalize_greek_gt(text))
    if drop_diaeresis:
        text = drop_iota_upsilon_diaeresis(text)
    return text


def page_width(xml_path: Path) -> int:
    root = ET.parse(xml_path).getroot()
    ns = root.tag.split("}")[0][1:]
    return int(root.find(f".//{{{ns}}}Page").get("imageWidth"))


def page_lines(xml_path: Path):
    """Yield (line id, text, polygon) for every transcribed TextLine."""
    root = ET.parse(xml_path).getroot()
    ns = root.tag.split("}")[0][1:]
    for line in root.iter(f"{{{ns}}}TextLine"):
        unicode_el = line.find(f"{{{ns}}}TextEquiv/{{{ns}}}Unicode")
        if unicode_el is not None and unicode_el.text and unicode_el.text.strip():
            points = line.find(f"{{{ns}}}Coords").get("points").split()
            polygon = [tuple(int(v) for v in point.split(",")) for point in points]
            yield line.get("id"), unicode_el.text.strip(), polygon


def crop_line(page, polygon, scale: float, pad: int = 2):
    """Crop the polygon's bounding box; pixels outside the polygon become white."""
    from PIL import Image, ImageDraw

    scaled = [(x * scale, y * scale) for x, y in polygon]
    xs, ys = [p[0] for p in scaled], [p[1] for p in scaled]
    box = (
        max(0, int(min(xs)) - pad),
        max(0, int(min(ys)) - pad),
        min(page.width, int(max(xs)) + pad + 1),
        min(page.height, int(max(ys)) + pad + 1),
    )
    crop = page.crop(box)
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).polygon([(x - box[0], y - box[1]) for x, y in scaled], fill=255)
    white = Image.new(crop.mode, crop.size, (255, 255, 255) if crop.mode == "RGB" else 255)
    return Image.composite(crop, white, mask)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--drop-diaeresis", action="store_true")
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--extract-to", type=Path, default=None)
    args = parser.parse_args()
    out_path = args.out or args.root / "erhetoric_gt_normalized.tsv"

    rows, before, after = [], Counter(), Counter()
    manifests: dict[str, list[str]] = {}
    for split, name in SPLIT_FILES.items():
        with open(args.root / "splits" / name, encoding="utf8") as handle:
            for entry in csv.DictReader(handle):
                xml_path = args.root / "pagexml" / entry["manuscript"] / entry["xml_filename"]
                page = scale = None
                if args.extract_to:
                    from PIL import Image

                    image_path = args.images / entry["manuscript"] / f"{xml_path.stem}.jpg"
                    page = Image.open(image_path).convert("RGB")
                    scale = page.width / page_width(xml_path)
                for line_id, raw, polygon in page_lines(xml_path):
                    norm = normalize_erhetoric(raw, args.drop_diaeresis)
                    before.update(unicodedata.normalize("NFC", raw))
                    after.update(norm)
                    rows.append((split, entry["manuscript"], xml_path.stem, line_id, raw, norm))
                    if page is not None:
                        name = f"{xml_path.stem}__{line_id}.jpg"
                        image_dir = args.extract_to / "image"
                        image_dir.mkdir(parents=True, exist_ok=True)
                        crop_line(page, polygon, scale).save(image_dir / name, quality=95)
                        manifests.setdefault(split, []).append(f"{name}\t{norm}")

    with open(out_path, "w", encoding="utf8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None)
        writer.writerow(["split", "manuscript", "page", "line_id", "raw", "normalized"])
        writer.writerows(rows)

    for split, lines in manifests.items():
        (args.extract_to / f"gt_{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf8")

    changed = sum(raw != norm for *_, raw, norm in rows)
    print(f"wrote {len(rows)} lines to {out_path} ({changed} changed)")
    print("per split:", dict(Counter(r[0] for r in rows)))
    for char in sorted(set(before) | set(after), key=lambda c: before[c] - after[c]):
        if before[char] != after[char]:
            print(f"  U+{ord(char):04X} {char!r}: {before[char]} -> {after[char]}")


if __name__ == "__main__":
    main()
