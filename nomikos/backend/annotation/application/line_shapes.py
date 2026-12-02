"""Union and cut of line polygons for the editor's manual merge and split.

Shapely rather than the hand-written arithmetic in ``segment_health.geometry``:
these operations take arbitrary human input (any selection of lines, a cut drawn
at any angle), which is general polygon boolean work, and shapely is already in
the platform image for the segment merge. The segment-health helpers stay for
the narrow fixes they were written for.

Every output is a single simple ring in the ``[[x, y], ...]`` form the ``lines``
table stores, without the closing point, and with only duplicate and exactly
collinear points removed, so the outline keeps every real corner it had.
"""

from __future__ import annotations

import math
import unicodedata

from shapely import make_valid
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import split as shapely_split
from shapely.ops import unary_union

from backend.annotation.application.line_geometry import default_baseline_from_polygon
from backend.annotation.application.segment_health.geometry import clip_baseline, clip_half
from backend.core.exceptions import ValidationError

Points = list[list[float]]

#: A piece of a cut smaller than this share of the original is a sliver from a
#: cut that grazed the edge, not a second line.
MIN_PIECE_AREA_RATIO = 0.005

#: Mirrors ``MAX_LINE_GEOMETRY_POINTS`` in the document schemas, the most points
#: a line may carry through any write route.
MAX_RING_POINTS = 256

#: How many times the gap-closing distance is widened before giving up on a
#: morphological close and falling back to the convex hull.
_CLOSE_ATTEMPTS = 6


class CutError(ValidationError):
    """The requested cut does not divide the segment into two pieces."""


# -- shared cleanup ----------------------------------------------------------


def _all_integral(rings: list[Points]) -> bool:
    return all(float(value).is_integer() for ring in rings for point in ring for value in point)


def _round_point(x: float, y: float, integral: bool) -> list[float]:
    if integral:
        return [int(round(x)), int(round(y))]
    return [round(x, 1), round(y, 1)]


def _collinear(prev: list[float], cur: list[float], nxt: list[float]) -> bool:
    cross = (cur[0] - prev[0]) * (nxt[1] - prev[1]) - (cur[1] - prev[1]) * (nxt[0] - prev[0])
    return abs(cross) <= 1e-9


def simplify_ring(points: Points) -> Points:
    """Drop repeated points and points lying exactly on the line through their neighbours."""
    ring: Points = []
    for point in points:
        if not ring or list(point) != ring[-1]:
            ring.append(list(point))
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring.pop()
    index = 0
    while len(ring) > 3 and index < len(ring):
        prev, cur, nxt = ring[index - 1], ring[index], ring[(index + 1) % len(ring)]
        if cur == nxt or _collinear(prev, cur, nxt):
            del ring[index]
            # The neighbour before may now be collinear with its new pair.
            index = max(index - 1, 0)
        else:
            index += 1
    return ring


def _ring_from(polygon: Polygon, integral: bool) -> Points:
    """The exterior of ``polygon`` as a stored ring, holes dropped."""
    exterior = Polygon(polygon.exterior)
    if len(exterior.exterior.coords) - 1 > MAX_RING_POINTS:
        exterior = _within_point_cap(exterior)
    coords = list(exterior.exterior.coords)[:-1]
    ring = simplify_ring([_round_point(x, y, integral) for x, y in coords])
    if integral and not Polygon(ring).is_valid:
        # Rounding to whole pixels folded a narrow spot onto itself. A tenth of a
        # pixel is what every other geometry path stores, so fall back to that.
        ring = simplify_ring([_round_point(x, y, False) for x, y in coords])
    return _at_least_four(ring)


def _within_point_cap(polygon: Polygon) -> Polygon:
    """The least simplification that brings a ring under the stored-geometry cap.

    Only ever reached by a merge of many detailed outlines; a ring over the cap
    could be stored here but never saved again through the editor.
    """
    tolerance = 0.25
    simplified = polygon
    while len(simplified.exterior.coords) - 1 > MAX_RING_POINTS:
        candidate = polygon.simplify(tolerance, preserve_topology=True)
        if isinstance(candidate, Polygon) and not candidate.is_empty:
            simplified = candidate
        tolerance *= 2
    return simplified


def _at_least_four(ring: Points) -> Points:
    """Pad a triangle with the midpoint of its longest edge.

    The line schemas take four points at least, so a three-point piece (a corner
    cut off diagonally) would be stored and then refused on the editor's next save.
    """
    if len(ring) != 3:
        return ring
    edges = [(index, math.dist(ring[index], ring[(index + 1) % 3])) for index in range(3)]
    index = max(edges, key=lambda edge: edge[1])[0]
    start, end = ring[index], ring[(index + 1) % 3]
    middle = [round((start[0] + end[0]) / 2, 1), round((start[1] + end[1]) / 2, 1)]
    return ring[: index + 1] + [middle] + ring[index + 1 :]


def _polygonal(geometry: BaseGeometry) -> list[Polygon]:
    if isinstance(geometry, Polygon):
        return [geometry] if not geometry.is_empty else []
    if isinstance(geometry, (MultiPolygon, GeometryCollection)):
        return [part for item in geometry.geoms for part in _polygonal(item)]
    return []


def _valid_polygon(points: Points) -> list[Polygon]:
    """The polygonal content of a stored ring, repaired if it self-intersects."""
    if len(points) < 3:
        return []
    polygon = Polygon(points)
    if polygon.is_valid:
        return [polygon]
    return [part for part in _polygonal(make_valid(polygon)) if part.area > 0]


# -- union merge -------------------------------------------------------------


def _largest_gap(components: list[Polygon]) -> float:
    """The widest of the gaps between each component and its nearest neighbour."""
    gaps = []
    for index, component in enumerate(components):
        others = [other for j, other in enumerate(components) if j != index]
        gaps.append(min(component.distance(other) for other in others))
    return max(gaps)


def _close_gaps(union: BaseGeometry) -> Polygon:
    """One polygon from a union that came apart, bridging each gap and no more.

    A morphological close (grow by ``d``, shrink by ``d``) with mitred joins, so
    square corners come back square. ``d`` starts just over half the widest gap
    any piece has to its nearest neighbour, which is the least that makes every
    piece touch one other; a chain of pieces can still leave two clusters apart,
    so it is widened until the result is one polygon.
    """
    components = _polygonal(union)
    distance = _largest_gap(components) / 2 + 0.5
    for _ in range(_CLOSE_ATTEMPTS):
        closed = union.buffer(distance, join_style="mitre").buffer(-distance, join_style="mitre")
        parts = _polygonal(closed)
        if len(parts) == 1:
            return parts[0]
        distance *= 1.5
    hull = union.convex_hull
    return hull if isinstance(hull, Polygon) else Polygon()


def union_polygon_group(pieces: list[Points]) -> Points:
    """One simple outline covering every piece, with gaps bridged and holes dropped."""
    integral = _all_integral(pieces)
    polygons = [polygon for piece in pieces for polygon in _valid_polygon(piece)]
    if not polygons:
        return [list(point) for piece in pieces for point in piece]
    union = unary_union(polygons)
    parts = _polygonal(union)
    merged = parts[0] if len(parts) == 1 else _close_gaps(union)
    if merged.is_empty:
        return [list(point) for piece in pieces for point in piece]
    return _ring_from(Polygon(merged.exterior), integral)


# -- split -------------------------------------------------------------------


def reads_rtl(text: str) -> bool:
    """Right to left when the first strong character is R or AL (Syriac, Hebrew, Arabic)."""
    for char in text:
        kind = unicodedata.bidirectional(char)
        if kind in ("R", "AL"):
            return True
        if kind == "L":
            return False
    return False


def offset_cut_x(polygon: Points, baseline: Points, ratio: float, *, rtl: bool) -> float:
    """Where a caret at ``ratio`` of the text falls, measured along the line.

    The baseline's horizontal span when it has one (it is where the writing is),
    else the outline's.
    """
    xs = [point[0] for point in baseline] if len(baseline) >= 2 else []
    if not xs or max(xs) - min(xs) <= 0:
        xs = [point[0] for point in polygon]
    x0, x1 = min(xs), max(xs)
    return x1 - ratio * (x1 - x0) if rtl else x0 + ratio * (x1 - x0)


def _check_pieces(original: Polygon, pieces: list[Polygon]) -> None:
    floor = original.area * MIN_PIECE_AREA_RATIO
    if len(pieces) != 2 or any(piece.area <= floor for piece in pieces):
        raise CutError("The cut must cross the segment once")


def _source_polygon(points: Points) -> Polygon:
    polygons = _valid_polygon(points)
    if len(polygons) != 1:
        raise CutError("The segment outline is not a simple polygon")
    return polygons[0]


def split_at_x(points: Points, x: float, *, rtl: bool) -> tuple[Points, Points]:
    """Cut vertically at ``x``: the first piece in reading order comes first."""
    integral = _all_integral([points])
    source = _source_polygon(points)
    left = Polygon(clip_half(points, x, keep_left=True))
    right = Polygon(clip_half(points, x, keep_left=False))
    pieces = [piece for piece in (left, right) if len(piece.exterior.coords) >= 4]
    _check_pieces(source, pieces)
    left_ring, right_ring = (_ring_from(piece, integral) for piece in pieces)
    return (right_ring, left_ring) if rtl else (left_ring, right_ring)


def split_by_line(
    points: Points, start: list[float], end: list[float], *, rtl: bool
) -> tuple[Points, Points]:
    """Cut along the straight line through ``start`` and ``end``.

    The segment drawn on the canvas is extended both ways past the outline, so a
    stroke that stops short of an edge still cuts. The first piece is the left
    (right, for right-to-left text) one when the cut is steeper than 45 degrees,
    else the upper one.
    """
    integral = _all_integral([points])
    source = _source_polygon(points)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        raise CutError("The cut must cross the segment once")
    minx, miny, maxx, maxy = source.bounds
    centre = source.centroid
    reach = 2 * (math.hypot(maxx - minx, maxy - miny) + centre.distance(Point(start)))
    ux, uy = dx / length, dy / length
    cutter = LineString(
        [
            (start[0] - ux * reach, start[1] - uy * reach),
            (start[0] + ux * reach, start[1] + uy * reach),
        ]
    )
    pieces = _polygonal(shapely_split(source, cutter))
    _check_pieces(source, pieces)
    if abs(dy) > abs(dx):
        pieces.sort(key=lambda piece: piece.centroid.x, reverse=rtl)
    else:
        pieces.sort(key=lambda piece: piece.centroid.y)
    first, second = (_ring_from(piece, integral) for piece in pieces)
    return first, second


def piece_baseline(original: Points, piece: Points) -> Points:
    """The original baseline clipped to a piece, or one derived from its outline.

    The clip is kept only where at least half of it runs inside the piece: a cut
    across a line (upper and lower halves) leaves both pieces the same x range,
    and only the one the baseline actually sits in should inherit it.
    """
    xs = [point[0] for point in piece]
    clipped = clip_baseline(original, min(xs), max(xs)) if original else []
    if len(clipped) >= 2:
        track = LineString(clipped)
        outline = Polygon(piece).buffer(2)
        if track.length > 0 and outline.intersection(track).length >= track.length / 2:
            return clipped
    return [list(point) for point in default_baseline_from_polygon([list(p) for p in piece])]


__all__ = [
    "MIN_PIECE_AREA_RATIO",
    "CutError",
    "offset_cut_x",
    "piece_baseline",
    "reads_rtl",
    "simplify_ring",
    "split_at_x",
    "split_by_line",
    "union_polygon_group",
]
