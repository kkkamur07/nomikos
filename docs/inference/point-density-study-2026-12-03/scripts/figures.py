"""Before/after point-level crops for the worst offenders, plus per-polygon clutter counts.

Usage: python figures.py POLYGONS_JSON FIG_DIR
Left panel: the polygon as produced (red dots). Right panel: after Douglas-Peucker 0.5 px
(green dots). Worst offender = the polygon with most edges under 2 px in its source.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from analyze import douglas_peucker, edge_lengths, ring, turn_angles  # noqa: E402

#: (source, file stem, window width in page px, upsampling so 1 px gaps stay visible)
PICKS = [
    ("merge: envelope (health fragment), neighbour lines", "envelope_merge", 520, 2.0),
    ("serving: ppocr", "ppocr_serving", 110, 7.0),
    ("merge: union (editor merge), neighbour lines", "union_merge", 520, 2.0),
]


MAX_WIDTH = 800


def clutter(points) -> tuple[int, int]:
    """Edges under 2 px first (what the user sees), near-collinear vertices as tie-break."""
    r = ring(points)
    angles = turn_angles(r)
    return int((edge_lengths(r) < 2).sum()), int(np.nansum(angles < 5))


def panel(image: Image.Image, r: np.ndarray, colour: str, box: tuple[int, int, int, int], SCALE: float) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = image.crop(box).convert("RGB")
    SCALE = min(SCALE, MAX_WIDTH / (x1 - x0))
    crop = crop.resize((int((x1 - x0) * SCALE), int((y1 - y0) * SCALE)), Image.LANCZOS)
    # Quantize the page only, so the drawn dots keep their exact colours in the PNG palette.
    crop = crop.quantize(colors=120).convert("RGB")
    draw = ImageDraw.Draw(crop)
    pts = [((x - x0) * SCALE, (y - y0) * SCALE) for x, y in r]
    draw.line(pts + [pts[0]], fill=(40, 90, 200), width=1)
    for x, y in pts:
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=colour)
    draw.rectangle([0, 0, 92, 18], fill="white")
    draw.text((6, 4), f"{len(r)} points", fill=colour)
    return crop


def main() -> None:
    data = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for source, lines in data.items():
        affected = sum(1 for line in lines if len(ring(line["points"])) >= 3
                       and (edge_lengths(ring(line["points"])) < 2).any())
        print(f"{source}: {affected} of {len(lines)} polygons have an edge under 2 px")
    for source, stem, width, scale in PICKS:
        line = max(data[source], key=lambda item: clutter(item["points"]))
        r = ring(line["points"])
        after = douglas_peucker(r, 0.5)
        image = Image.open(line["image"])
        # The densest stretch: a window around the shortest-edge cluster, at most 520 px wide.
        short = np.where(edge_lengths(r) < 2)[0]
        centre = r[short[len(short) // 2]] if len(short) else r.mean(0)
        x0 = int(max(r[:, 0].min() - 10, centre[0] - width / 2))
        x1 = int(min(r[:, 0].max() + 10, x0 + width))
        if width < 200:  # close-up: only the edge the cluster sits on
            y0, y1 = int(centre[1] - 25), int(centre[1] + 25)
        else:
            y0, y1 = int(r[:, 1].min() - 12), int(r[:, 1].max() + 12)
        box = (max(x0, 0), max(y0, 0), min(x1, image.width), min(y1, image.height))
        left = panel(image, r, "#d62728", box, scale)
        right = panel(image, after, "#2ca02c", box, scale)
        gap = 16
        sheet = Image.new("RGB", (left.width, left.height * 2 + gap), "white")
        sheet.paste(left, (0, 0))
        sheet.paste(right, (0, left.height + gap))
        path = out / f"{stem}_before_after.png"
        sheet.quantize(colors=256, dither=Image.Dither.NONE).save(path, optimize=True)
        print(f"{path.name}: {line['page']} line {line['idx']}, {len(r)} -> {len(after)} points, window {box}")


if __name__ == "__main__":
    main()
