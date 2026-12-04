"""Polygon geometry helpers for segment preprocessing.

numpy only, by design: the platform API imports ``tidy_ring`` and
``tidy_ring_capped`` for merges, splits and segment ingest, and its production
image installs neither opencv nor pyclipper. ``_approx_poly_dp`` is a port of
OpenCV's closed ``approxPolyDP`` that returns the same points, and
``_is_simple_ring`` is an exact integer segment-intersection test.
"""

from __future__ import annotations

import math
from typing import NotRequired, TypedDict

import numpy as np

MIN_VERTEX_SPACING_PX = 3.0

#: Douglas-Peucker budget of ``tidy_ring``: the most a removed vertex may sit
#: off the outline that replaces it. At 0.5 px no recognition crop box moves on
#: the study pages (docs/inference/point-density-study-2026-12-03).
TIDY_TOLERANCE_PX = 0.5

#: ppocr serving's budget. Its traced outlines carry one-pixel steps that 0.5 px
#: keeps; 1 px removes them at the measured cost of a crop box moving on about
#: 2% of lines (13 of 572 on the study pages).
PPOCR_TIDY_TOLERANCE_PX = 1.0

#: Passes of Douglas-Peucker before ``tidy_ring`` stops looking for a fixed point.
_TIDY_PASSES = 8

#: The simplicity check works on integers; coordinates are scaled by this and
#: rounded first, so a thousandth of a pixel is still resolved exactly.
_SIMPLE_SCALE = 1000

#: Rows of the pairwise edge test handled at once, to bound its memory.
_SIMPLE_BLOCK = 128

#: The most points ``tidy_ring`` will work on. Its simplicity check is quadratic,
#: and agent output reaches it unchecked, so a longer ring comes back unchanged
#: (``tidy_ring_capped`` clamps it first). Four times the stored-geometry cap,
#: because an envelope merge of two capped lines legitimately goes over 256
#: before its tidy brings it back under.
TIDY_MAX_POINTS = 1024

#: The largest coordinate ``tidy_ring`` accepts. Scaled by ``_SIMPLE_SCALE``,
#: the simplicity check's products stay inside int64 up to about this; a page is
#: never a million pixels across, so anything larger is returned unchanged.
TIDY_MAX_COORDINATE = 1_000_000.0

#: The most vertices ``clamp_polygon_vertices`` runs Douglas-Peucker on. A
#: longer input is first thinned to this by keeping every k-th vertex, so a
#: hostile ring costs linear time; real boundaries are far under it.
CLAMP_INPUT_LIMIT = 4096


def distance(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def bbox(points: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def line_height(points: list[list[float]]) -> float:
    _, y0, _, y1 = bbox(points)
    return max(y1 - y0, 1.0)


def clean_polygon(
    points: list[list[float]],
    *,
    min_distance: float,
    min_vertices: int = 3,
) -> list[list[float]]:
    if len(points) < 2:
        return points

    working = [[float(point[0]), float(point[1])] for point in points]
    if len(working) >= 2 and distance(working[0], working[-1]) <= min_distance:
        working.pop()

    if len(working) < 2:
        return points

    cleaned: list[list[float]] = [working[0]]
    for point in working[1:]:
        if distance(point, cleaned[-1]) > min_distance:
            cleaned.append(point)

    if len(cleaned) >= 2 and distance(cleaned[0], cleaned[-1]) <= min_distance:
        cleaned.pop()

    return cleaned if len(cleaned) >= min_vertices else points


def _approx_poly_dp(xy: np.ndarray, epsilon: float) -> list[int]:
    """Indices of the vertices OpenCV's ``approxPolyDP(closed=True)`` keeps, in its order.

    A line-for-line port of OpenCV 4's ``approxPolyDP_`` for float32 contours:
    the farthest-pair start (three passes), the iterative split stack, and the
    final pass that drops nearly collinear points. Differences are taken in
    float32 and products in float64, as the C++ does, so the result matches
    ``cv2.approxPolyDP`` point for point (tests/inference/unit compares them).
    """
    pts = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    count = len(pts)
    if count == 0:
        return []
    xs, ys = pts[:, 0], pts[:, 1]
    eps2 = float(epsilon) * float(epsilon)

    # 1. Approximately the two farthest points of the contour.
    right_start = 0
    pos = 0
    max_dist = 0.0
    for _ in range(3):
        pos = (pos + right_start) % count
        order = (pos + np.arange(1, count)) % count
        dx = (xs[order] - xs[pos]).astype(np.float64)
        dy = (ys[order] - ys[pos]).astype(np.float64)
        dist = dx * dx + dy * dy
        max_dist = 0.0
        if len(dist):
            far = int(np.argmax(dist))
            if dist[far] > 0:
                max_dist = float(dist[far])
                right_start = far + 1

    # 2. Split each slice at its farthest point until every one is within epsilon.
    kept: list[int] = []
    stack: list[tuple[int, int]] = []
    if max_dist <= eps2:
        kept.append(pos)
    else:
        far_index = (right_start + pos) % count
        stack = [(far_index, pos), (pos, far_index)]
    while stack:
        start, end = stack.pop()
        span = (end - start) % count
        within = True
        if span > 1:
            dx0 = float(xs[end] - xs[start])
            dy0 = float(ys[end] - ys[start])
            inner = (start + np.arange(1, span)) % count
            px = (xs[inner] - xs[start]).astype(np.float64)
            py = (ys[inner] - ys[start]).astype(np.float64)
            offsets = np.abs(py * dx0 - px * dy0)
            worst = int(np.argmax(offsets))
            within = float(offsets[worst]) ** 2 <= eps2 * (dx0 * dx0 + dy0 * dy0)
        if within:
            kept.append(start)
        else:
            split = int(inner[worst])
            stack.append((split, end))
            stack.append((start, split))

    # 3. Drop points left on an almost straight run, in place, as OpenCV does.
    dst = kept
    count = len(dst)
    new_count = count
    start = dst[count - 1]
    pt = dst[0]
    read = 1 % count
    write = 0
    step = 0
    while step < count and new_count > 2:
        end = dst[read]
        read = (read + 1) % count
        dx = float(xs[end] - xs[start])
        dy = float(ys[end] - ys[start])
        ax = xs[pt] - xs[start]
        ay = ys[pt] - ys[start]
        offset = abs(float(ax) * dy - float(ay) * dx)
        forward = float(ax * (xs[end] - xs[pt]) + ay * (ys[end] - ys[pt]))
        if (
            offset * offset <= 0.5 * eps2 * (dx * dx + dy * dy)
            and dx != 0
            and dy != 0
            and forward >= 0
        ):
            new_count -= 1
            dst[write] = start = end
            write = (write + 1) % count
            pt = dst[read]
            read = (read + 1) % count
            step += 2
            continue
        dst[write] = start = pt
        write = (write + 1) % count
        pt = end
        step += 1
    return dst[:new_count]


def approx_polygon(points: list[list[float]], *, epsilon: float) -> list[list[float]]:
    if len(points) < 3:
        return points
    contour = np.array(points, dtype=np.float32).reshape(-1, 2)
    kept = _approx_poly_dp(contour, epsilon)
    if len(kept) < 3:
        return points
    return [[float(contour[i, 0]), float(contour[i, 1])] for i in kept]


def _signed_area(ring: list[tuple[float, float]]) -> float:
    total = 0.0
    for index, (x0, y0) in enumerate(ring):
        x1, y1 = ring[(index + 1) % len(ring)]
        total += x0 * y1 - x1 * y0
    return total / 2


def _orientation(p0: np.ndarray, p1: np.ndarray, q: np.ndarray) -> np.ndarray:
    d = p1 - p0
    r = q - p0
    return np.sign(d[..., 0] * r[..., 1] - d[..., 1] * r[..., 0])


def _in_box(p0: np.ndarray, p1: np.ndarray, q: np.ndarray) -> np.ndarray:
    lo = np.minimum(p0, p1)
    hi = np.maximum(p0, p1)
    return np.all((lo <= q) & (q <= hi), axis=-1)


def _is_simple_ring(ring: list[tuple[float, float]]) -> bool:
    """One simple ring: no edge crosses or touches another, no pinch, no spike.

    Coordinates are scaled by ``_SIMPLE_SCALE`` and rounded to integers, so
    every orientation test is exact. Edges that share no vertex may not meet
    at all (that catches crossings, a vertex on another edge, and a repeated
    vertex), and two consecutive edges may not fold back over each other.
    A ring that passes has one piece whose area is its own signed area.
    """
    p = np.rint(np.asarray(ring, dtype=np.float64) * _SIMPLE_SCALE).astype(np.int64)
    n = len(p)
    if n < 3:
        return False
    nxt = np.roll(p, -1, axis=0)
    incoming = p - np.roll(p, 1, axis=0)
    outgoing = nxt - p
    if np.any(np.all(outgoing == 0, axis=1)):
        return False
    turn = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    along = incoming[:, 0] * outgoing[:, 0] + incoming[:, 1] * outgoing[:, 1]
    if np.any((turn == 0) & (along < 0)):
        return False
    index = np.arange(n)
    aj, bj = p[None, :, :], nxt[None, :, :]
    for lo in range(0, n, _SIMPLE_BLOCK):
        rows = index[lo : lo + _SIMPLE_BLOCK, None]
        ai = p[lo : lo + _SIMPLE_BLOCK, None, :]
        bi = nxt[lo : lo + _SIMPLE_BLOCK, None, :]
        gap = (index[None, :] - rows) % n
        apart = (gap > 1) & (gap < n - 1)
        d1, d2 = _orientation(aj, bj, ai), _orientation(aj, bj, bi)
        d3, d4 = _orientation(ai, bi, aj), _orientation(ai, bi, bj)
        meet = (d1 * d2 < 0) & (d3 * d4 < 0)
        meet |= (d1 == 0) & _in_box(aj, bj, ai)
        meet |= (d2 == 0) & _in_box(aj, bj, bi)
        meet |= (d3 == 0) & _in_box(ai, bi, aj)
        meet |= (d4 == 0) & _in_box(ai, bi, bj)
        if np.any(meet & apart):
            return False
    return True


def _dp_pass(ring: list[tuple[float, float]], tolerance_px: float) -> list[tuple[float, float]]:
    """One closed Douglas-Peucker pass (``_approx_poly_dp``), as the input's own vertices."""
    return [ring[i] for i in _approx_poly_dp(np.array(ring, dtype=np.float32), tolerance_px)]


def tidy_ring(
    points: list[list[float]], *, tolerance_px: float = TIDY_TOLERANCE_PX
) -> list[list[float]]:
    """Drop vertices that change the outline by less than ``tolerance_px``.

    Removes exact repeats and a closing point, then runs closed Douglas-Peucker
    (``_approx_poly_dp``, the same points as ``cv2.approxPolyDP``) at
    ``tolerance_px`` until it removes nothing more. The result is kept only when
    it has at least 4 points, its signed area keeps the input's sign and it is
    still one simple ring (``_is_simple_ring``); otherwise the input comes back
    unchanged, as given. Never adds or moves a vertex, and
    ``tidy_ring(tidy_ring(x)) == tidy_ring(x)``.

    Douglas-Peucker at a smaller tolerance keeps every vertex a larger one keeps,
    so tidying at 0.5 px a ring that was tidied at 1 px changes nothing.

    A ring of more than ``TIDY_MAX_POINTS`` points, or with a coordinate that is
    not finite or exceeds ``TIDY_MAX_COORDINATE``, also comes back unchanged, so
    the work is bounded whatever the caller passes.
    """
    if len(points) < 4 or len(points) > TIDY_MAX_POINTS:
        return points
    try:
        values = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return points
    if (
        values.ndim != 2
        or values.shape[1] != 2
        or not np.all(np.isfinite(values))
        or np.abs(values).max() > TIDY_MAX_COORDINATE
    ):
        return points
    ring: list[tuple[float, float]] = []
    for point in points:
        vertex = (float(point[0]), float(point[1]))
        if not ring or vertex != ring[-1]:
            ring.append(vertex)
    while len(ring) > 1 and ring[0] == ring[-1]:
        ring.pop()
    if len(ring) < 4:
        return points
    area = _signed_area(ring)
    if area == 0:
        return points

    current = ring
    for _ in range(_TIDY_PASSES):
        candidate = _dp_pass(current, tolerance_px)
        if len(candidate) == len(current):
            break
        if len(candidate) < 4:
            break
        candidate_area = _signed_area(candidate)
        if candidate_area * area <= 0 or not _is_simple_ring(candidate):
            break
        current = candidate
    if len(current) == len(points):
        return points
    return [[x, y] for x, y in current]


def tidy_ring_capped(
    points: list[list[float]],
    max_points: int,
    *,
    tolerance_px: float = TIDY_TOLERANCE_PX,
) -> list[list[float]]:
    """``tidy_ring``, then ``clamp_polygon_vertices`` if the ring is still over the cap.

    A ring too long for ``tidy_ring`` (over ``TIDY_MAX_POINTS``) is clamped
    first and the clamped ring tidied, so the result is always under the cap.
    """
    if len(points) > TIDY_MAX_POINTS:
        points = clamp_polygon_vertices(points, max_points=max_points)
    return clamp_polygon_vertices(
        tidy_ring(points, tolerance_px=tolerance_px), max_points=max_points
    )


def clamp_polygon_vertices(
    points: list[list[float]],
    *,
    max_points: int,
    min_points: int = 4,
) -> list[list[float]]:
    """Reduce a polygon to at most ``max_points`` vertices, never below four.

    The stored-geometry cap (``MAX_LINE_GEOMETRY_POINTS`` on the platform,
    mirrored by ``nomikos_inference.admission``) refuses polygons denser than
    ``max_points``. ``simplify_blla_boundary`` thins a raw boundary but does not
    target that cap, so every polygon is clamped here before it reaches the
    segment contract. The floor is four because the contract requires a polygon,
    not a triangle.

    An input over ``CLAMP_INPUT_LIMIT`` vertices is thinned to that many first
    (every k-th vertex, as the final fallback does), which bounds the work.
    """
    if len(points) <= max_points:
        return points
    if len(points) > CLAMP_INPUT_LIMIT:
        stride = len(points) / CLAMP_INPUT_LIMIT
        points = [points[int(i * stride)] for i in range(CLAMP_INPUT_LIMIT)]

    result = points
    epsilon = 1.0
    for _ in range(40):
        candidate = approx_polygon(points, epsilon=epsilon)
        candidate = clean_polygon(candidate, min_distance=MIN_VERTEX_SPACING_PX)
        if len(candidate) < min_points:
            break
        result = candidate
        if len(result) <= max_points:
            return result
        epsilon *= 1.5

    # ``approxPolyDP`` flattened as far as it can without collapsing below a
    # triangle; keep every k-th vertex so the ring still follows the shape.
    if len(result) > max_points:
        step = len(result) / max_points
        result = [result[int(round(i * step))] for i in range(max_points)]
    return result


class BllaSimplificationMetrics(TypedDict):
    """Metrics ``simplify_blla_boundary`` reports alongside the cleaned ring.

    The spacing/epsilon entries are only present when the boundary had at
    least four points and was actually run through the simplifier.
    """

    simplification_status: str
    raw_point_count: int
    simplified_point_count: int
    min_vertex_spacing: NotRequired[float]
    epsilon: NotRequired[float]


def simplify_blla_boundary(
    points: list[list[float]],
    *,
    min_distance: float = MIN_VERTEX_SPACING_PX,
) -> tuple[list[list[float]], BllaSimplificationMetrics]:
    """Lightweight Douglas-Peucker + spacing cleanup for raw BLLA boundaries."""
    if len(points) < 4:
        return points, {
            "simplification_status": "unchanged",
            "raw_point_count": len(points),
            "simplified_point_count": len(points),
        }

    height_px = line_height(points)
    spacing = max(min_distance, 0.02 * height_px)
    reference = clean_polygon(points, min_distance=spacing)
    epsilon = max(2.0, 0.015 * height_px)
    simplified = approx_polygon(reference, epsilon=epsilon)
    simplified = clean_polygon(simplified, min_distance=spacing)
    if len(simplified) < 4:
        simplified = reference if len(reference) >= 4 else points
    status = "blla_boundary_simplified" if simplified != points else "blla_boundary_unchanged"

    return simplified, {
        "simplification_status": status,
        "raw_point_count": len(points),
        "simplified_point_count": len(simplified),
        "min_vertex_spacing": spacing,
        "epsilon": epsilon,
    }
