"""Polygon geometry helpers for segment preprocessing."""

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

#: pyclipper works on integers; coordinates are scaled by this before the
#: simplicity check, so a tenth of a pixel is still resolved exactly.
_CLIPPER_SCALE = 1000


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


def approx_polygon(points: list[list[float]], *, epsilon: float) -> list[list[float]]:
    import cv2

    if len(points) < 3:
        return points
    contour = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    simplified = cv2.approxPolyDP(contour, epsilon, closed=True)
    if simplified is None or len(simplified) < 3:
        return points
    return [[float(x), float(y)] for x, y in simplified.reshape(-1, 2)]


def _signed_area(ring: list[tuple[float, float]]) -> float:
    total = 0.0
    for index, (x0, y0) in enumerate(ring):
        x1, y1 = ring[(index + 1) % len(ring)]
        total += x0 * y1 - x1 * y0
    return total / 2


def _is_simple_like(ring: list[tuple[float, float]], area: float) -> bool:
    """One simple piece with the same signed area: no self-intersection, no pinch.

    ``pyclipper.SimplifyPolygon`` splits a ring at every crossing and every
    touching vertex, so a valid ring comes back as one piece of the same area.
    """
    import pyclipper

    scaled = [(round(x * _CLIPPER_SCALE), round(y * _CLIPPER_SCALE)) for x, y in ring]
    try:
        pieces = pyclipper.SimplifyPolygon(scaled, pyclipper.PFT_NONZERO)
    except pyclipper.ClipperException:
        return False
    if len(pieces) != 1:
        return False
    piece_area = abs(pyclipper.Area(pieces[0])) / _CLIPPER_SCALE**2
    return abs(piece_area - abs(area)) <= max(1e-6 * abs(area), 0.01)


def _dp_pass(ring: list[tuple[float, float]], tolerance_px: float) -> list[tuple[float, float]]:
    """One closed ``cv2.approxPolyDP`` pass, mapped back onto the input vertices."""
    import cv2

    contour = np.array(ring, dtype=np.float32).reshape(-1, 1, 2)
    kept = cv2.approxPolyDP(contour, tolerance_px, closed=True)
    if kept is None:
        return ring
    # approxPolyDP hands back float32 copies; look each one up so the result is
    # made of the caller's own coordinates and never a rounded neighbour.
    by_key = {}
    for point in ring:
        by_key.setdefault(tuple(np.float32(point).tolist()), point)
    out = [by_key.get(tuple(point)) for point in kept.reshape(-1, 2).tolist()]
    if any(point is None for point in out):
        return ring
    return out


def tidy_ring(
    points: list[list[float]], *, tolerance_px: float = TIDY_TOLERANCE_PX
) -> list[list[float]]:
    """Drop vertices that change the outline by less than ``tolerance_px``.

    Removes exact repeats and a closing point, then runs closed Douglas-Peucker
    (``cv2.approxPolyDP``) at ``tolerance_px`` until it removes nothing more.
    The result is kept only when it has at least 4 points and is still one simple
    ring with the same signed area as the input; otherwise the input comes back
    unchanged, as given. Never adds or moves a vertex, and
    ``tidy_ring(tidy_ring(x)) == tidy_ring(x)``.

    Douglas-Peucker at a smaller tolerance keeps every vertex a larger one keeps,
    so tidying at 0.5 px a ring that was tidied at 1 px changes nothing.
    """
    if len(points) < 4:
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
        if candidate_area * area <= 0 or not _is_simple_like(candidate, candidate_area):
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
    """``tidy_ring``, then ``clamp_polygon_vertices`` if the ring is still over the cap."""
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
    """
    if len(points) <= max_points:
        return points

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
