"""Run blla and ppocr-segment locally on one page per manuscript and dump the served lines.

Usage: python run_segmenters.py OUT_DIR
Reads images from the local hf-release raw folder and weights from ~/.nomikos/hf/cache.
Served defaults only (params=None), which is what the platform gets.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from nomikos_inference.architectures.blla.blla import run_blla_segment
from nomikos_inference.architectures.ppocr_det.ppocr_det import run_ppocr_det_segment

RAW = Path("/Users/krishuagarwal/Desktop/Programming/python/nomikos/data/hf-release/raw")
CACHE = Path.home() / ".nomikos/hf/cache"
PAGES = {
    "armenian-p172": ("armenian/ms-p-172", 2),
    "armenian-ucla": ("armenian/ms-ucla-ms", 2),
    "greek-grec1360": ("byzantine-greek-manuscripts/grec1360", 1),
    "greek-smmj": ("byzantine-greek-manuscripts/0216-smmj-00036-221", 1),
    "coptic-napoli": ("coptic/napoli-ib1010-27", 2),
    "coptic-vatican": ("coptic/vatican-copt-borg-109", 2),
    "syriac-alqosh65": ("eastsyriac/alqosh65", 2),
    "syriac-chapter4": ("eastsyriac/chapter4", 2),
}
RUNNERS = {
    "blla": (run_blla_segment, CACHE / "blla-segment/stable/blla.onnx"),
    "ppocr": (run_ppocr_det_segment, CACHE / "ppocr-segment/stable/ppocrv6-det.onnx"),
}


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for key, (folder, index) in PAGES.items():
        images = sorted((RAW / folder / "images").iterdir())
        xmls = sorted((RAW / folder / "page").iterdir())
        image, xml = images[index], xmls[index]
        if image.stem != xml.stem:
            raise SystemExit(f"image and PAGE XML do not pair: {image} {xml}")
        data = image.read_bytes()
        for name, (runner, model) in RUNNERS.items():
            start = time.perf_counter()
            response = runner(data, model_path=model, params=None)
            lines = [
                {
                    "points": line.points,
                    "baseline": line.baseline["points"] if isinstance(line.baseline, dict) else line.baseline,
                    "meta": dict(line.source_metadata or {}),
                }
                for line in response.lines
            ]
            payload = {"page": key, "image": str(image), "xml": str(xml), "segmenter": name, "lines": lines}
            (out / f"{key}__{name}.json").write_text(json.dumps(payload, default=str))
            print(f"{key:18s} {name:6s} lines={len(lines):3d} {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
