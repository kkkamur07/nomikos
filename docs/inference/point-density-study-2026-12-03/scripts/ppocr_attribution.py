"""Which ppocr stage makes the short edges: rerun with growth off and with a looser outline fit.

Usage: python ppocr_attribution.py SEG_DIR (reads the image list from the run_segmenters.py dumps)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze import edge_lengths, ring, turn_angles  # noqa: E402, I001
from nomikos_inference.architectures.ppocr_det.ppocr_det import (  # noqa: E402
    run_ppocr_det_segment,
)

MODEL = Path.home() / ".nomikos/hf/cache/ppocr-segment/stable/ppocrv6-det.onnx"
VARIANTS = {
    "served default (growth 1.35, outline 0.5 px)": None,
    "growth off (vertical_growth 1.0)": {"vertical_growth": 1.0},
    "outline fit 1.0 px (growth on)": {"outline_tolerance_px": 1.0},
}

images = sorted({json.loads(p.read_text())["image"] for p in Path(sys.argv[1]).glob("*__ppocr.json")})
print("| ppocr variant | Polygons | Points median / p90 / max | Edges < 1 / 2 / 3 px | Polygons with an edge < 2 px | Turn < 5 deg | Integer coords |")
print("|---|---|---|---|---|---|---|")
for name, params in VARIANTS.items():
    counts, gaps, turns, affected, integral, total = [], [], [], 0, 0, 0
    for image in images:
        for line in run_ppocr_det_segment(Path(image).read_bytes(), model_path=MODEL, params=params).lines:
            r = ring(line.points)
            e = edge_lengths(r)
            a = turn_angles(r)
            counts.append(len(r))
            gaps.extend(e.tolist())
            turns.extend(a[~np.isnan(a)].tolist())
            affected += bool((e < 2).any())
            integral += bool(np.all(r == np.round(r)))
            total += 1
    g, c = np.array(gaps), np.array(counts)
    print(f"| {name} | {total} | {np.median(c):.0f} / {np.percentile(c, 90):.0f} / {c.max()} | "
          f"{(g < 1).mean():.1%} / {(g < 2).mean():.1%} / {(g < 3).mean():.1%} | {affected} | "
          f"{(np.array(turns) < 5).mean():.1%} | {integral} of {total} |", flush=True)
