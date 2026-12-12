"""Measure point density per source and simulate cleanups.

Usage:
  PYTHONPATH=<worktree>/nomikos:<worktree> python analyze.py SEG_DIR DB_JSON OUT_DIR

SEG_DIR holds the run_segmenters.py dumps, DB_JSON a read-only dump of the local
kalamos_editor ``lines`` table. Writes measurements.md, cleanup.md and polygons.json
(the per-source rings, used by figures.py) into OUT_DIR.
"""

from __future__ import annotations

import heapq
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely import hausdorff_distance
from shapely.geometry import LineString, Polygon

from backend.annotation.application.line_shapes import split_at_x, union_polygon_group
from backend.annotation.application.segment_health.geometry import merge_polygons

PAGE_NS = re.compile(r"\{.*\}")


# -- loading -------------------------------------------------------------------


def stored_lines(xml_path: str) -> list[dict]:
    """Coords and Baseline of every TextLine in a platform PAGE XML export."""
    import xml.etree.ElementTree as ET

    # Local files the platform itself exported, not untrusted input.
    root = ET.parse(xml_path).getroot()  # noqa: S314
    out = []
    for element in root.iter():
        if PAGE_NS.sub("", element.tag) != "TextLine":
            continue
        coords = baseline = None
        for child in element:
            tag = PAGE_NS.sub("", child.tag)
            if tag == "Coords":
                coords = child.get("points")
            elif tag == "Baseline":
                baseline = child.get("points")
        if not coords:
            continue
        parse = lambda s: [[float(v) for v in p.split(",")] for p in s.split()]  # noqa: E731
        out.append({"points": parse(coords), "baseline": parse(baseline) if baseline else []})
    return out


def load_sources(seg_dir: Path, db_json: Path) -> dict[str, list[dict]]:
    """Every ring we measure, grouped by where it came from."""
    sources: dict[str, list[dict]] = defaultdict(list)
    stored_seen: set[str] = set()
    for dump in sorted(seg_dir.glob("*.json")):
        payload = json.loads(dump.read_text())
        segmenter, page = payload["segmenter"], payload["page"]
        for index, line in enumerate(payload["lines"]):
            sources[f"serving: {segmenter}"].append(
                {"page": page, "image": payload["image"], "idx": index, **line}
            )
        if payload["xml"] not in stored_seen:
            stored_seen.add(payload["xml"])
            for index, line in enumerate(stored_lines(payload["xml"])):
                sources["stored on prod (PAGE XML export)"].append(
                    {"page": page, "image": payload["image"], "idx": index, **line}
                )
    for line in json.loads(db_json.read_text()):
        baseline = line.get("baseline")
        if isinstance(baseline, dict):
            baseline = baseline.get("points") or []
        sources["stored local DB (kalamos_editor, kraken + manual)"].append(
            {"page": str(line.get("part")), "image": None, "idx": 0,
             "points": line["points"], "baseline": baseline or []}
        )
    add_merges(sources)
    return sources


def add_merges(sources: dict[str, list[dict]]) -> None:
    """Merge outputs: neighbour pairs and split-then-rejoin, both merge paths."""
    for key in ("serving: blla", "serving: ppocr", "stored on prod (PAGE XML export)"):
        by_page: dict[str, list[dict]] = defaultdict(list)
        for line in sources[key]:
            by_page[line["page"]].append(line)
        short = key.split(": ")[-1].split(" ")[0]
        for page, lines in by_page.items():
            for first, second in list(zip(lines, lines[1:], strict=False))[:15]:
                pieces = [first["points"], second["points"]]
                common = {"page": page, "image": first["image"], "idx": first["idx"],
                          "baseline": [first["baseline"], second["baseline"]]}
                sources["merge: union (editor merge), neighbour lines"].append(
                    {**common, "points": union_polygon_group(pieces), "from": short})
                sources["merge: envelope (health fragment), neighbour lines"].append(
                    {**common, "points": merge_polygons(*pieces), "from": short})
            for line in lines[:15]:
                xs = [p[0] for p in line["points"]]
                try:
                    left, right = split_at_x(line["points"], (min(xs) + max(xs)) / 2, rtl=False)
                except Exception:  # noqa: BLE001, S112 - a line that cannot be cut is skipped
                    continue
                common = {"page": page, "image": line["image"], "idx": line["idx"],
                          "baseline": [line["baseline"]]}
                sources["merge: union, split then rejoined"].append(
                    {**common, "points": union_polygon_group([left, right]), "from": short})
                sources["merge: envelope, split then rejoined"].append(
                    {**common, "points": merge_polygons(left, right), "from": short})


# -- per-ring measurements -------------------------------------------------------


def ring(points) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(array) > 1 and np.allclose(array[0], array[-1]):
        array = array[:-1]
    return array


def edge_lengths(r: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.roll(r, -1, axis=0) - r, axis=1)


def turn_angles(r: np.ndarray) -> np.ndarray:
    """Turn at each vertex in degrees (0 = straight on, 180 = full reversal), NaN on a zero edge."""
    incoming = r - np.roll(r, 1, axis=0)
    outgoing = np.roll(r, -1, axis=0) - r
    norms = np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.einsum("ij,ij->i", incoming, outgoing) / norms
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def describe(lines: list[dict]) -> dict:
    counts, gaps, turns = [], [], []
    spikes = slivers = invalid = 0
    for line in lines:
        r = ring(line["points"])
        counts.append(len(r))
        if len(r) < 3:
            invalid += 1
            continue
        gaps.extend(edge_lengths(r).tolist())
        angles = turn_angles(r)
        turns.extend(angles[~np.isnan(angles)].tolist())
        spikes += int(np.nansum(angles > 170))
        polygon = Polygon(r)
        invalid += not polygon.is_valid
        slivers += polygon.area < 1.0
    gaps_a, turns_a, counts_a = np.array(gaps), np.array(turns), np.array(counts)
    return {
        "polygons": len(lines),
        "median": float(np.median(counts_a)),
        "p90": float(np.percentile(counts_a, 90)),
        "max": int(counts_a.max()),
        "gap<1": float((gaps_a < 1).mean()),
        "gap<2": float((gaps_a < 2).mean()),
        "gap<3": float((gaps_a < 3).mean()),
        "turn<5": float((turns_a < 5).mean()),
        "spikes": spikes,
        "slivers": slivers,
        "invalid": invalid,
    }


# -- cleanups -----------------------------------------------------------------------


def drop_close(points: np.ndarray, d: float) -> np.ndarray:
    """Keep a point only when it is at least ``d`` from the last kept one (ring aware)."""
    kept = [points[0]]
    for point in points[1:]:
        if np.hypot(*(point - kept[-1])) >= d:
            kept.append(point)
    while len(kept) > 3 and np.hypot(*(kept[0] - kept[-1])) < d:
        kept.pop()
    return np.array(kept) if len(kept) >= 4 else points


def douglas_peucker(points: np.ndarray, tolerance: float) -> np.ndarray:
    simplified = Polygon(points).simplify(tolerance, preserve_topology=True)
    if simplified.is_empty or simplified.geom_type != "Polygon":
        return points
    out = ring(np.asarray(simplified.exterior.coords))
    return out if len(out) >= 4 else points


def cv2_dp_checked(points: np.ndarray, tolerance: float) -> np.ndarray:
    """cv2.approxPolyDP (what the shapely-free inference wheel has), kept only if still valid."""
    out = cv2.approxPolyDP(points.astype(np.float32).reshape(-1, 1, 2), tolerance, True).reshape(-1, 2)
    out = out.astype(np.float64)
    if len(out) < 4 or not Polygon(out).is_valid:
        return points
    return out


def visvalingam(points: np.ndarray, area: float) -> np.ndarray:
    """Remove the vertex with the smallest triangle area until all are >= ``area`` px^2."""
    n = len(points)
    if n <= 4:
        return points
    prev = list(range(-1, n - 1))
    prev[0] = n - 1
    nxt = list(range(1, n + 1))
    nxt[-1] = 0
    alive = [True] * n
    version = [0] * n

    def tri(i: int) -> float:
        a, b, c = points[prev[i]], points[i], points[nxt[i]]
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2

    heap = [(tri(i), i, 0) for i in range(n)]
    heapq.heapify(heap)
    remaining = n
    while heap and remaining > 4:
        value, i, ver = heapq.heappop(heap)
        if not alive[i] or ver != version[i]:
            continue
        if value >= area:
            break
        alive[i] = False
        remaining -= 1
        p, q = prev[i], nxt[i]
        nxt[p], prev[q] = q, p
        for j in (p, q):
            version[j] += 1
            heapq.heappush(heap, (tri(j), j, version[j]))
    out = points[[i for i in range(n) if alive[i]]]
    return out if Polygon(out).is_valid or not Polygon(points).is_valid else points


CLEANUPS = (
    [(f"drop < {d} px", lambda r, d=d: drop_close(r, d)) for d in (1, 2, 3)]
    + [(f"DP {t} px", lambda r, t=t: douglas_peucker(r, t)) for t in (0.5, 1, 1.5, 2)]
    + [(f"VW {a} px2", lambda r, a=a: visvalingam(r, a)) for a in (0.5, 1, 2, 4)]
    + [("cv2 DP 0.5 px, kept if valid", lambda r: cv2_dp_checked(r, 0.5)),
       ("cv2 DP 1 px, kept if valid", lambda r: cv2_dp_checked(r, 1.0))]
    + [("DP 0.5 px, then drop < 2 px", lambda r: drop_close(douglas_peucker(r, 0.5), 2)),
       ("VW 2 px2, then DP 0.5 px", lambda r: douglas_peucker(visvalingam(r, 2), 0.5))]
)


def integer_mask(points: np.ndarray, origin: tuple[int, int], shape: tuple[int, int]) -> np.ndarray:
    """The recognition crop mask: round to int, then cv2.fillPoly, as crop.py does."""
    poly = np.round(points).astype(np.int32) - np.array(origin, dtype=np.int32)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask > 0


def crop_change(before: np.ndarray, after: np.ndarray) -> tuple[bool, float]:
    """(bbox moved, farthest flipped crop pixel from the original mask edge, in px)."""
    b0 = np.round(before).astype(int)
    b1 = np.round(after).astype(int)
    bbox_moved = bool((b0.min(0) != b1.min(0)).any() or (b0.max(0) != b1.max(0)).any())
    low = np.minimum(b0.min(0), b1.min(0)) - 3
    high = np.maximum(b0.max(0), b1.max(0)) + 3
    shape = (int(high[1] - low[1] + 1), int(high[0] - low[0] + 1))
    m0 = integer_mask(before, tuple(low), shape)
    m1 = integer_mask(after, tuple(low), shape)
    flipped = m0 ^ m1
    if not flipped.any():
        return bbox_moved, 0.0
    # Distance of each pixel to the original mask boundary.
    inside = cv2.distanceTransform(m0.astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((~m0).astype(np.uint8), cv2.DIST_L2, 5)
    depth = np.where(m0, inside, outside)
    return bbox_moved, float(depth[flipped].max())


def baseline_inside(polygon: Polygon, baseline: list) -> float:
    """Length of the baseline (or of each baseline, for a merge) inside the polygon."""
    polylines = baseline if baseline and isinstance(baseline[0][0], list) else [baseline]
    polylines = [b for b in polylines if len(b) >= 2 and LineString(b).length > 0]
    if not polylines:
        return math.nan
    grown = polygon.buffer(0.5)
    return sum(grown.intersection(LineString(b)).length for b in polylines)


def evaluate(lines: list[dict], name: str, cleanup) -> dict:
    before_n = after_n = 0
    hausdorff, ious, far_flips, gaps_after, turns_after = [], [], [], [], []
    baseline_lost = invalid_new = bbox_moved = 0
    for line in lines:
        r = ring(line["points"])
        if len(r) < 4:
            continue
        original = Polygon(r)
        if not original.is_valid:
            continue
        out = cleanup(r)
        before_n += len(r)
        after_n += len(out)
        new = Polygon(out)
        if not new.is_valid:
            invalid_new += 1
            continue
        gaps_after.extend(edge_lengths(out).tolist())
        angles = turn_angles(out)
        turns_after.extend(angles[~np.isnan(angles)].tolist())
        hausdorff.append(hausdorff_distance(original.exterior, new.exterior, densify=0.05))
        union = original.union(new).area
        ious.append(original.intersection(new).area / union if union else 1.0)
        b0, b1 = baseline_inside(original, line["baseline"]), baseline_inside(new, line["baseline"])
        if not math.isnan(b0) and b1 < b0 - 1.0:
            baseline_lost += 1
        moved, far = crop_change(r, out)
        bbox_moved += moved
        far_flips.append(far)
    h, i, f = np.array(hausdorff), np.array(ious), np.array(far_flips)
    return {
        "cleanup": name,
        "reduction": 1 - after_n / before_n if before_n else 0.0,
        "hausdorff_p99": float(np.percentile(h, 99)) if len(h) else 0.0,
        "hausdorff_max": float(h.max()) if len(h) else 0.0,
        "iou_min": float(i.min()) if len(i) else 1.0,
        "iou_mean": float(i.mean()) if len(i) else 1.0,
        "baseline_lost": baseline_lost,
        "invalid": invalid_new,
        "bbox_moved": bbox_moved,
        "crop_flip_gt1px": int((f > 1.0 + 1e-6).sum()),
        "crop_flip_max": float(f.max()) if len(f) else 0.0,
        "n": len(h),
        "gap<2_after": float((np.array(gaps_after) < 2).mean()) if gaps_after else 0.0,
        "turn<5_after": float((np.array(turns_after) < 5).mean()) if turns_after else 0.0,
    }


# -- output ---------------------------------------------------------------------------


def main() -> None:
    seg_dir, db_json, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    sources = load_sources(seg_dir, db_json)

    rows = ["| Source | Polygons | Points median / p90 / max | Gaps < 1 / 2 / 3 px | Turn < 5 deg | Spikes | Slivers | Invalid |",
            "|---|---|---|---|---|---|---|---|"]
    for key, lines in sources.items():
        s = describe(lines)
        rows.append(
            f"| {key} | {s['polygons']} | {s['median']:.0f} / {s['p90']:.0f} / {s['max']} | "
            f"{s['gap<1']:.1%} / {s['gap<2']:.1%} / {s['gap<3']:.1%} | {s['turn<5']:.1%} | "
            f"{s['spikes']} | {s['slivers']} | {s['invalid']} |"
        )
    (out / "measurements.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))

    sections = []
    for key in ("serving: blla", "serving: ppocr", "stored on prod (PAGE XML export)",
                "merge: union (editor merge), neighbour lines", "merge: envelope (health fragment), neighbour lines",
                "merge: union, split then rejoined", "merge: envelope, split then rejoined"):
        table = [f"\n### {key}\n",
                 "| Cleanup | Points removed | Hausdorff p99 / max (px) | IoU min / mean | Baseline lost | Invalid | Crop bbox moved | Crop pixel flipped > 1 px from edge (count, max px) | Left: gaps < 2 px / turn < 5 deg |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for name, cleanup in CLEANUPS:
            e = evaluate(sources[key], name, cleanup)
            table.append(
                f"| {name} | {e['reduction']:.1%} | {e['hausdorff_p99']:.2f} / {e['hausdorff_max']:.2f} | "
                f"{e['iou_min']:.4f} / {e['iou_mean']:.4f} | {e['baseline_lost']} | {e['invalid']} | "
                f"{e['bbox_moved']} of {e['n']} | {e['crop_flip_gt1px']}, {e['crop_flip_max']:.2f} | {e['gap<2_after']:.1%} / {e['turn<5_after']:.1%} |"
            )
        sections.append("\n".join(table))
        print(sections[-1], flush=True)
    (out / "cleanup.md").write_text("\n".join(sections) + "\n")

    keep = {k: [{key: line[key] for key in ("page", "image", "idx", "points", "baseline")}
                for line in v if line.get("image")] for k, v in sources.items()}
    (out / "polygons.json").write_text(json.dumps(keep))


if __name__ == "__main__":
    main()
