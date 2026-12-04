"""``tidy_ring``: Douglas-Peucker point cleanup for served and stored line rings.

Synthetic rings pin the rules (what goes, what stays, when the input comes back
unchanged). The real-polygon fixture (145 rings from the 2026-12-03 point-density
study pages: ppocr served before the tidy, health envelope merges and editor union
merges, with baselines) holds the quality bounds the study measured: at 0.5 px no
recognition crop box moves, and ppocr's 1 px budget stays inside its measured cost.
"""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from pathlib import Path

import cv2
import numpy as np
import pytest
from shapely import hausdorff_distance
from shapely.geometry import LineString, Polygon

from nomikos_inference.preprocessing.segment_geometry import (
    PPOCR_TIDY_TOLERANCE_PX,
    TIDY_MAX_POINTS,
    TIDY_TOLERANCE_PX,
    _approx_poly_dp,
    _is_simple_ring,
    tidy_ring,
    tidy_ring_capped,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "tidy_rings.json"
RINGS = json.loads(FIXTURE.read_text())["rings"]
STRICT_SOURCES = (
    "ppocr",
    "envelope_neighbours",
    "envelope_split_rejoined",
    "union_neighbours",
    "union_split_rejoined",
)
#: The study's ppocr 1 px cost: 13 of 572 served lines had their crop box move.
PPOCR_BOX_MOVE_SHARE = 13 / 572


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _signed_area(points: list[list[float]]) -> float:
    return (
        sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )
        / 2
    )


# -- rules ---------------------------------------------------------------------


def test_collinear_and_repeated_points_go() -> None:
    ring = [[0, 0], [5, 0], [5, 0], [10, 0], [10, 10], [5, 10], [0, 10], [0, 0]]

    assert tidy_ring(ring) == [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]


def test_points_within_the_budget_go_and_points_past_it_stay() -> None:
    ring = [[0, 0], [50, 0.4], [100, 0], [100, 20], [50, 21.0], [0, 20]]

    assert tidy_ring(ring) == [[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [50.0, 21.0], [0.0, 20.0]]


def test_one_pixel_staircase_step_is_kept_at_half_a_pixel() -> None:
    """Documents the limit: a real pixel step survives 0.5 px, and goes at ppocr's 1 px."""
    ring = [[0, 0], [10, 0], [10, 1], [80, 1], [80, 20], [0, 20]]

    assert tidy_ring(ring) == [[float(x), float(y)] for x, y in ring]
    assert len(tidy_ring(ring, tolerance_px=PPOCR_TIDY_TOLERANCE_PX)) < len(ring)


def test_a_ring_that_would_self_intersect_comes_back_unchanged() -> None:
    """Two arms 1 px apart: dropping the upper wall's 0.45 px dip cuts through the
    lower wall's 1.2 px bump, so plain Douglas-Peucker crosses itself."""
    ring = [
        [0, -10],
        [110, -10],
        [110, 10],
        [0, 10],
        [0, 1],
        [50, 1.45],
        [100, 1],
        [100, 0],
        [50, 1.2],
        [0, 0],
    ]
    contour = np.array(ring, dtype=np.float32).reshape(-1, 1, 2)
    plain = cv2.approxPolyDP(contour, TIDY_TOLERANCE_PX, True).reshape(-1, 2).tolist()

    assert Polygon(ring).is_valid
    assert not Polygon(plain).is_valid
    assert tidy_ring(ring) is ring


def test_bow_tie_input_is_returned_as_given() -> None:
    bow_tie = [[0, 0], [10, 10], [10, 0], [0, 10]]

    assert tidy_ring(bow_tie) is bow_tie


# -- numpy port of cv2.approxPolyDP and the simplicity check ---------------------


def _random_rings(count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    rings = []
    for _ in range(count):
        n = int(rng.integers(4, 80))
        angles = np.sort(rng.uniform(0, 2 * np.pi, n))
        radii = rng.uniform(5, 50, n)
        scale = float(rng.choice([1, 2, 10]))
        rings.append(
            np.round(np.c_[100 + radii * np.cos(angles), 100 + radii * np.sin(angles)] * scale)
            / scale
        )
    return rings


@pytest.mark.parametrize("epsilon", [0.5, 1.0, 2.0, 7.5])
def test_numpy_douglas_peucker_keeps_exactly_the_points_cv2_keeps(epsilon: float) -> None:
    """The platform image has no opencv, so ``tidy_ring`` runs a port; it must agree."""
    rings = [np.asarray(ring["points"], dtype=np.float32) for ring in RINGS]
    rings += [ring.astype(np.float32) for ring in _random_rings(500)]
    for ring in rings:
        expected = cv2.approxPolyDP(ring.reshape(-1, 1, 2), epsilon, closed=True).reshape(-1, 2)
        assert ring[_approx_poly_dp(ring, epsilon)].tolist() == expected.tolist()


def test_simplicity_check_rejects_crossings_pinches_and_spikes() -> None:
    assert _is_simple_ring([(0, 0), (10, 0), (10, 10), (0, 10)])
    assert not _is_simple_ring([(0, 0), (10, 10), (10, 0), (0, 10)])  # crossing
    pinch = [(0, 0), (5, 5), (10, 0), (10, 10), (5, 5), (0, 10)]
    assert not _is_simple_ring(pinch)  # one vertex visited twice
    near = [(0, 0), (10, 0), (10, 10), (5, 0.01), (0, 10)]  # a hundredth of a pixel clear
    assert _is_simple_ring(near)
    assert not _is_simple_ring([(0, 0), (10, 0), (10, 10), (5, 0), (0, 10)])  # vertex on an edge
    assert not _is_simple_ring([(0, 0), (10, 0), (5, 0), (5, 10)])  # folds back on itself


def test_never_fewer_than_four_points() -> None:
    # A near-triangle: DP at a large tolerance would leave three corners.
    ring = [[0, 0], [10, 0], [10, 0.3], [0, 10]]

    assert len(tidy_ring(ring, tolerance_px=5.0)) >= 4
    assert tidy_ring([[0, 0], [1, 0], [0, 1]]) == [[0, 0], [1, 0], [0, 1]]


@pytest.mark.parametrize("tolerance", [TIDY_TOLERANCE_PX, PPOCR_TIDY_TOLERANCE_PX])
def test_idempotent_subset_same_orientation_on_every_fixture_ring(tolerance: float) -> None:
    for record in RINGS:
        points = record["points"]
        once = tidy_ring(points, tolerance_px=tolerance)
        assert tidy_ring(once, tolerance_px=tolerance) == once
        originals = {(float(x), float(y)) for x, y in points}
        assert all((x, y) in originals for x, y in once)
        assert len(once) >= 4
        assert _signed_area(once) * _signed_area(points) > 0


def test_half_pixel_after_ppocr_one_pixel_changes_nothing() -> None:
    """Backend ingest (0.5 px) on a ring ppocr served at 1 px neither undoes nor redoes it.

    Douglas-Peucker at a smaller tolerance keeps every vertex the larger one keeps,
    and the 1 px result is already a fixed point, so the 0.5 px pass is a no-op.
    """
    for record in RINGS:
        served = tidy_ring(record["points"], tolerance_px=PPOCR_TIDY_TOLERANCE_PX)
        assert tidy_ring(served, tolerance_px=TIDY_TOLERANCE_PX) == served


def test_capped_variant_holds_the_cap() -> None:
    wavy = [[float(x), 10.0 + 3.0 * math.sin(x / 2.0)] for x in range(0, 600, 2)]
    ring = wavy + [[598.0, 40.0], [0.0, 40.0]]

    assert len(tidy_ring_capped(ring, 64)) <= 64
    assert tidy_ring_capped(_rect(0, 0, 10, 10), 256) == _rect(0, 0, 10, 10)


# -- quality bounds on the real-polygon fixture ----------------------------------


def _crop_change(before: list[list[float]], after: list[list[float]]) -> tuple[bool, float]:
    """(integer crop box moved, farthest flipped crop pixel from the original edge in px).

    The crop is cut as ``calamari/preprocessing/crop.py`` cuts it: round to whole
    pixels, then ``cv2.fillPoly``.
    """
    b0 = np.round(np.asarray(before, dtype=np.float64)).astype(int)
    b1 = np.round(np.asarray(after, dtype=np.float64)).astype(int)
    moved = bool((b0.min(0) != b1.min(0)).any() or (b0.max(0) != b1.max(0)).any())
    low = np.minimum(b0.min(0), b1.min(0)) - 3
    high = np.maximum(b0.max(0), b1.max(0)) + 3
    shape = (int(high[1] - low[1] + 1), int(high[0] - low[0] + 1))
    masks = []
    for ring in (b0, b1):
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(mask, [(ring - low).astype(np.int32)], 255)
        masks.append(mask > 0)
    flipped = masks[0] ^ masks[1]
    if not flipped.any():
        return moved, 0.0
    inside = cv2.distanceTransform(masks[0].astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((~masks[0]).astype(np.uint8), cv2.DIST_L2, 5)
    depth = np.where(masks[0], inside, outside)
    return moved, float(depth[flipped].max())


def _baseline_inside(polygon: Polygon, baselines: list[list[list[float]]]) -> float:
    grown = polygon.buffer(0.5)
    tracks = [LineString(b) for b in baselines if len(b) >= 2 and LineString(b).length > 0]
    return sum(grown.intersection(track).length for track in tracks)


def _measure(record: dict, tolerance: float) -> dict:
    before = Polygon(record["points"])
    after_points = tidy_ring(record["points"], tolerance_px=tolerance)
    after = Polygon(after_points)
    union = before.union(after).area
    moved, flip = _crop_change(record["points"], after_points)
    return {
        "valid": after.is_valid,
        "hausdorff": hausdorff_distance(before.exterior, after.exterior, densify=0.05),
        "iou": before.intersection(after).area / union if union else 1.0,
        "baseline_shrink": _baseline_inside(before, record["baselines"])
        - _baseline_inside(after, record["baselines"]),
        "box_moved": moved,
        "flip": flip,
        "removed": len(record["points"]) - len(after_points),
    }


@pytest.mark.parametrize("source", STRICT_SOURCES)
def test_half_pixel_keeps_every_crop(source: str) -> None:
    records = [record for record in RINGS if record["source"] == source]
    assert records
    for record in records:
        m = _measure(record, TIDY_TOLERANCE_PX)
        where = f"{record['page']} {source}"
        assert m["valid"], where
        assert m["hausdorff"] <= 0.6, where
        assert m["iou"] >= 0.97, where
        assert m["baseline_shrink"] <= 1.0, where
        assert not m["box_moved"], where
        assert m["flip"] <= 1.0 + 1e-6, where


def test_envelope_merges_lose_most_of_their_points() -> None:
    """A regression to a no-op fails here: the study removed 50 to 65%."""
    records = [record for record in RINGS if record["source"].startswith("envelope")]
    before = sum(len(record["points"]) for record in records)
    removed = sum(_measure(record, TIDY_TOLERANCE_PX)["removed"] for record in records)

    assert removed / before >= 0.40


def test_ppocr_one_pixel_stays_within_its_measured_cost() -> None:
    records = [record for record in RINGS if record["source"] == "ppocr"]
    measured = [_measure(record, PPOCR_TIDY_TOLERANCE_PX) for record in records]

    for record, m in zip(records, measured, strict=True):
        assert m["valid"], record["page"]
        assert m["hausdorff"] <= 1.5, record["page"]
        assert m["iou"] >= 0.91, record["page"]
    moved = sum(m["box_moved"] for m in measured)
    assert moved / len(measured) <= PPOCR_BOX_MOVE_SHARE
    removed = sum(m["removed"] for m in measured) / sum(len(r["points"]) for r in records)
    assert removed >= 0.25


# -- bounded work on hostile input --------------------------------------------


def test_a_ring_too_long_to_tidy_comes_back_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    import nomikos_inference.preprocessing.segment_geometry as geometry

    calls: list[int] = []
    monkeypatch.setattr(geometry, "_is_simple_ring", lambda ring: calls.append(len(ring)) or True)
    ring = [[float(x), 0.0] for x in range(TIDY_MAX_POINTS)] + [[0.0, 10.0]]

    assert tidy_ring(ring) is ring
    assert calls == []


def test_huge_or_non_finite_coordinates_come_back_unchanged() -> None:
    far = 1e9
    huge = [[far, far], [far + 50, far], [far + 100, far], [far + 100, far + 20], [far, far + 20]]
    nan = [[0.0, 0.0], [50.0, 0.0], [100.0, 0.0], [100.0, float("nan")], [0.0, 20.0]]

    assert tidy_ring(huge) is huge
    assert tidy_ring(nan) is nan


def test_an_int_too_large_for_a_float_comes_back_unchanged() -> None:
    """``np.asarray(..., float64)`` raises OverflowError on such an int, not ValueError."""
    overflow = [[10**400, 0], [1, 1], [2, 2], [3, 3]]

    assert tidy_ring(overflow) is overflow


def test_a_million_point_ring_is_capped_in_linear_time_and_memory() -> None:
    count = 1_000_000
    ring = [
        [
            1000.0 + 500.0 * math.cos(2 * math.pi * i / count),
            1000.0 + 50.0 * math.sin(2 * math.pi * i / count),
        ]
        for i in range(count)
    ]

    tracemalloc.start()
    started = time.perf_counter()
    capped = tidy_ring_capped(ring, 256)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert elapsed < 2.0
    assert peak < 32 * 1024 * 1024
    assert 4 <= len(capped) <= 256
    assert Polygon(capped).is_valid
