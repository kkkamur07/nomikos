"""Cracks in union merges before and after the slit fill (``line_shapes._fill_slits``).

Usage: PYTHONPATH=<worktree>/nomikos:<worktree> python slit_check.py SEG_DIR

Same pairs as analyze.py: up to 15 neighbour pairs per page and source (blla,
ppocr, stored PAGE XML), and the first 15 lines of each split at the middle and
rejoined. A crack is an inlet narrower than ``SLIT_WIDTH_PX`` that runs between
the two pieces, after opening away the hundredth-of-a-pixel hairlines a buffer
round trip leaves along long edges; its depth is the longer side of its box.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).parent))
from analyze import stored_lines  # noqa: E402

from backend.annotation.application import line_shapes  # noqa: E402

FILL = line_shapes._fill_slits


def deepest_crack(ring, pieces) -> float:
    shape, radius = Polygon(ring), line_shapes.SLIT_WIDTH_PX / 2
    closed = shape.buffer(radius, join_style="mitre").buffer(-radius, join_style="mitre")
    gaps = closed.difference(shape).buffer(-0.1).buffer(0.1)
    near = [Polygon(piece).buffer(1.0) for piece in pieces]
    depth = 0.0
    for part in getattr(gaps, "geoms", [gaps]):
        if not part.is_empty and sum(part.intersects(piece) for piece in near) >= 2:
            x0, y0, x1, y1 = part.bounds
            depth = max(depth, x1 - x0, y1 - y0)
    return depth


def union(pieces, fill: bool):
    line_shapes._fill_slits = FILL if fill else (lambda merged, polygons, grid=None: merged)
    try:
        return line_shapes.union_polygon_group(pieces)
    finally:
        line_shapes._fill_slits = FILL


def main() -> None:
    pages: dict[str, list[list]] = defaultdict(list)
    for dump in sorted(Path(sys.argv[1]).glob("*.json")):
        payload = json.loads(dump.read_text())
        pages[payload["segmenter"]].append([line["points"] for line in payload["lines"]])
        if payload["segmenter"] == "blla":
            pages["stored"].append([line["points"] for line in stored_lines(payload["xml"])])
    rows = {"before": defaultdict(int), "after": defaultdict(int)}
    deepest = {"before": 0.0, "after": 0.0}
    split_changed = split_total = 0
    for lines_of_pages in pages.values():
        for lines in lines_of_pages:
            for a, b in list(zip(lines, lines[1:], strict=False))[:15]:
                for label, fill in (("before", False), ("after", True)):
                    depth = deepest_crack(union([a, b], fill), [a, b])
                    rows[label]["pairs"] += 1
                    rows[label]["crack >= 3 px"] += depth >= 3
                    rows[label]["crack >= 10 px"] += depth >= 10
                    deepest[label] = max(deepest[label], depth)
            for line in lines[:15]:
                xs = [p[0] for p in line]
                try:
                    halves = list(line_shapes.split_at_x(line, (min(xs) + max(xs)) / 2, rtl=False))
                except Exception:  # noqa: BLE001, S112 - a line that cannot be cut is skipped
                    continue
                split_total += 1
                split_changed += union(halves, True) != union(halves, False)
    print(
        "| Union merge, neighbour lines | Pairs | Crack >= 3 px deep | Crack >= 10 px deep | Deepest crack (px) |"
    )
    print("|---|---|---|---|---|")
    for label in ("before", "after"):
        r = rows[label]
        print(
            f"| {label} slit fill | {r['pairs']} | {r['crack >= 3 px']} | {r['crack >= 10 px']} | {deepest[label]:.0f} |"
        )
    print(
        f"\nSplit then rejoined: {split_changed} of {split_total} unions changed by the slit fill."
    )


if __name__ == "__main__":
    main()
