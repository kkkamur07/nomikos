"""Build the test fixtures for ``tidy_ring`` and the union slit fill.

Usage (from the worktree root, on run_segmenters.py dumps made BEFORE the serving
tidy, so the ppocr rings are the untidied served ones):
  PYTHONPATH=$PWD/nomikos:$PWD python build_tidy_fixture.py SEG_DIR

Writes tests/inference/fixtures/tidy_rings.json (ppocr and blla served rings,
health envelope merges and editor union merges with the tidy step switched off,
with baselines and page image sizes) and tests/nomikos/unit/fixtures/union_pairs.json
(real neighbour pairs that crack without the slit fill, and pairs more than 3 px apart).
"""

import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from shapely.geometry import Polygon

import backend.annotation.application.line_shapes as ls
import backend.annotation.application.segment_health.geometry as hg

seg = Path(sys.argv[1])


def ident(pts, *_, **__):
    return pts


# Merge outputs as the merge code builds them, before the tidy step.
ls.tidy_ring = ident
hg.tidy_ring_capped = lambda pts, cap, **k: pts

pages = []
blla = []
for dump in sorted(seg.glob("*__ppocr.json")):
    p = json.loads(dump.read_text())
    w, h = Image.open(p["image"]).size
    pages.append((p["page"], (w, h), p["lines"]))
    b = json.loads(dump.with_name(dump.name.replace("__ppocr", "__blla")).read_text())
    blla.append((b["page"], (w, h), b["lines"]))

rings = []


def add(source, page, size, points, baselines):
    rings.append(
        {
            "source": source,
            "page": page,
            "image_size": list(size),
            "points": points,
            "baselines": baselines,
        }
    )


for page, size, lines in pages:
    for line in lines[::10][:8]:  # ppocr served, every 10th line
        add("ppocr", page, size, line["points"], [line["baseline"]])
    for i in range(0, min(len(lines) - 1, 15), 4):  # neighbours, 4 per page
        a, b = lines[i], lines[i + 1]
        add(
            "envelope_neighbours",
            page,
            size,
            hg.merge_polygons(a["points"], b["points"]),
            [a["baseline"], b["baseline"]],
        )
        add(
            "union_neighbours",
            page,
            size,
            ls.union_polygon_group([a["points"], b["points"]]),
            [a["baseline"], b["baseline"]],
        )
    for line in lines[1:15:7]:  # split at the middle and rejoined, 2 per page
        xs = [q[0] for q in line["points"]]
        left, right = ls.split_at_x(line["points"], (min(xs) + max(xs)) / 2, rtl=False)
        add(
            "envelope_split_rejoined",
            page,
            size,
            hg.merge_polygons(left, right),
            [line["baseline"]],
        )
        add(
            "union_split_rejoined",
            page,
            size,
            ls.union_polygon_group([left, right]),
            [line["baseline"]],
        )
for page, size, lines in blla:
    for line in lines[::12][:2]:  # blla served, 2 per page
        add("blla", page, size, line["points"], [line["baseline"]])
out = Path("tests/inference/fixtures")
out.mkdir(parents=True, exist_ok=True)
payload = {
    "about": "Real line rings from the 2026-12-03 point-density study pages (ppocr served defaults "
    "before tidy, health envelope merges and editor union merges before tidy), with baselines and "
    "page image sizes. Built by docs/inference/point-density-study-2026-12-03/scripts/build_tidy_fixture.py.",
    "rings": rings,
}
(out / "tidy_rings.json").write_text(json.dumps(payload, separators=(",", ":")))
print(len(rings), Counter(r["source"] for r in rings), (out / "tidy_rings.json").stat().st_size)


# -- union pairs -----------------------------------------------------------------

orig_fill = ls._fill_slits


def inlets(pieces, merged):
    """(area, depth) of each inlet under 3 px wide between two pieces, hairlines opened away."""
    closed = merged.buffer(1.5, join_style="mitre").buffer(-1.5, join_style="mitre")
    gaps = closed.difference(merged).buffer(-0.1).buffer(0.1)
    near = [Polygon(p).buffer(1.0) for p in pieces]
    out = []
    for c in getattr(gaps, "geoms", [gaps]):
        if not c.is_empty and sum(c.intersects(q) for q in near) >= 2:
            x0, y0, x1, y1 = c.bounds
            out.append((c.area, max(x1 - x0, y1 - y0)))
    return out


slit, apart = [], []
for dump in sorted(seg.glob("*.json")):
    p = json.loads(dump.read_text())
    lines = p["lines"]
    for i in range(min(len(lines) - 1, 15)):
        a, b = lines[i]["points"], lines[i + 1]["points"]
        ls._fill_slits = lambda m, polys, grid=None: m  # noqa: ARG005
        old = Polygon(ls.union_polygon_group([a, b]))
        ls._fill_slits = orig_fill
        found = inlets([a, b], old)
        deep = max((d for _, d in found), default=0)
        gap = Polygon(a).distance(Polygon(b))
        rec = {"page": p["page"], "segmenter": p["segmenter"], "index": i, "pieces": [a, b]}
        if deep >= 10:
            slit.append((deep, rec))
        elif gap > 3 and not found:
            apart.append((gap, rec))
slit.sort(key=lambda t: -t[0])
# deepest per page/segmenter, up to 8
picked, seen = [], set()
for d, r in slit:
    k = (r["page"], r["segmenter"])
    if k in seen:
        continue
    seen.add(k)
    r["slit_length_px"] = round(d, 1)
    picked.append(r)
    if len(picked) == 8:
        break
far = [r | {"gap_px": round(g, 1)} for g, r in sorted(apart, key=lambda t: t[0])[:4]]
print(len(slit), "slit pairs;", [(r["page"], r["segmenter"], r["slit_length_px"]) for r in picked])
print(len(apart), "apart pairs;", [(r["page"], r["segmenter"], r["gap_px"]) for r in far])
out = Path("tests/nomikos/unit/fixtures")
out.mkdir(parents=True, exist_ok=True)
(out / "union_pairs.json").write_text(
    json.dumps(
        {
            "about": "Real neighbour-line pairs from the 2026-12-03 point-density study pages (served blla and ppocr). "
            "'slit' pairs nearly touch and left a crack under 3 px wide and at least 10 px deep in their union before the slit fill; "
            "'apart' pairs are more than 3 px apart everywhere. Built by "
            "docs/inference/point-density-study-2026-12-03/scripts/build_tidy_fixture.py.",
            "slit": picked,
            "apart": far,
        },
        separators=(",", ":"),
    )
)
