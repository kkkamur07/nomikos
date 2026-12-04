"""Union and cut geometry behind the editor's manual merge and split (ADR 0014)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from shapely.geometry import Polygon

from backend.annotation.application import line_shapes
from backend.annotation.application.line_shapes import (
    MAX_RING_POINTS,
    SLIT_WIDTH_PX,
    CutError,
    offset_cut_x,
    piece_baseline,
    reads_rtl,
    simplify_ring,
    split_at_x,
    split_by_line,
    union_polygon_group,
)
from nomikos_inference.preprocessing.segment_geometry import tidy_ring


def _rect(x0: float, x1: float, y0: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _shape(ring: list[list[float]]) -> Polygon:
    polygon = Polygon(ring)
    assert polygon.is_valid
    return polygon


class TestUnion:
    def test_touching_pieces_lose_their_shared_edge_points(self) -> None:
        ring = union_polygon_group([_rect(0, 10, 0, 10), _rect(10, 20, 0, 10)])

        assert sorted(map(tuple, ring)) == [(0, 0), (0, 10), (20, 0), (20, 10)]
        assert _shape(ring).area == 200

    def test_overlapping_pieces_give_their_union(self) -> None:
        ring = union_polygon_group([_rect(0, 10, 0, 10), _rect(5, 20, 2, 12)])

        expected = Polygon(_rect(0, 10, 0, 10)).union(Polygon(_rect(5, 20, 2, 12)))
        assert _shape(ring).symmetric_difference(expected).area == pytest.approx(0)

    def test_gapped_pieces_become_one_simple_polygon_with_a_tight_bridge(self) -> None:
        first, second = _rect(300, 600, 450, 550), _rect(700, 900, 460, 560)

        merged = _shape(union_polygon_group([first, second]))

        assert merged.covers(Polygon(first)) and merged.covers(Polygon(second))
        assert not merged.interiors
        # The pieces plus the 100 x 90 band between them where both reach.
        assert merged.area == pytest.approx(30000 + 20000 + 100 * 90, rel=0.01)

    def test_a_chain_of_gaps_still_closes_into_one_polygon(self) -> None:
        pieces = [_rect(0, 100, 0, 40), _rect(130, 200, 5, 45), _rect(260, 400, 0, 40)]

        merged = _shape(union_polygon_group(pieces))

        assert all(merged.covers(Polygon(piece)) for piece in pieces)
        assert merged.area < sum(Polygon(piece).area for piece in pieces) + 90 * 45

    def test_holes_are_dropped(self) -> None:
        frame = [_rect(0, 100, 0, 10), _rect(0, 100, 30, 40), _rect(0, 10, 0, 40)]
        frame.append(_rect(90, 100, 0, 40))

        merged = _shape(union_polygon_group(frame))

        assert not merged.interiors
        assert merged.area == 4000

    def test_integer_input_stays_integer_and_fractional_input_keeps_a_tenth(self) -> None:
        whole = union_polygon_group([_rect(0, 10, 0, 10), _rect(15, 20, 0, 10)])
        fractional = union_polygon_group([_rect(0.5, 10, 0, 10), _rect(15, 20, 0, 10)])

        assert all(isinstance(value, int) for point in whole for value in point)
        assert any(value == 0.5 for point in fractional for value in point)

    def test_a_detailed_union_is_held_under_the_point_cap(self) -> None:
        wavy = [[x * 2.0, 10.0 + (x % 2)] for x in range(300)]
        wavy += [[x * 2.0, 50.0 + (x % 2)] for x in reversed(range(300))]

        ring = union_polygon_group([wavy, _rect(700, 800, 10, 50)])

        assert 4 <= len(ring) <= MAX_RING_POINTS
        _shape(ring)


#: Real neighbour-line pairs from the 2026-12-03 point-density study pages.
PAIRS = json.loads((Path(__file__).parent / "fixtures" / "union_pairs.json").read_text())


def _deepest_crack(ring: list[list[float]], pieces: list[list[list[float]]]) -> float:
    """Length of the longest inlet narrower than ``SLIT_WIDTH_PX`` that runs between two pieces.

    Hairlines a hundredth of a pixel wide, which the buffer round trip leaves along
    any long edge, are opened away first; they are not cracks.
    """
    shape, radius = Polygon(ring), SLIT_WIDTH_PX / 2
    closed = shape.buffer(radius, join_style="mitre").buffer(-radius, join_style="mitre")
    gaps = closed.difference(shape).buffer(-0.1).buffer(0.1)
    near = [Polygon(piece).buffer(1.0) for piece in pieces]
    depth = 0.0
    for part in getattr(gaps, "geoms", [gaps]):
        if part.is_empty or sum(part.intersects(piece) for piece in near) < 2:
            continue
        x0, y0, x1, y1 = part.bounds
        depth = max(depth, x1 - x0, y1 - y0)
    return depth


def _without_slit_fill(monkeypatch: pytest.MonkeyPatch, pieces: list) -> list[list[float]]:
    with monkeypatch.context() as patch:
        patch.setattr(
            line_shapes, "_fill_slits", lambda merged, polygons, budget, grid=None: merged
        )
        return union_polygon_group(pieces)


class TestSlits:
    """Two nearly touching lines used to leave a 1 to 2 px crack deep into their union."""

    def test_a_one_pixel_slit_between_two_pieces_is_filled(self) -> None:
        upper = _rect(0, 100, 0, 10)
        lower = [[0, 11], [90, 11], [90, 10], [100, 10], [100, 20], [0, 20]]

        ring = union_polygon_group([upper, lower])

        assert _shape(ring).area == 2000
        assert sorted(map(tuple, ring)) == [(0, 0), (0, 20), (100, 0), (100, 20)]

    def test_a_gap_wider_than_the_slit_width_is_left_open(self) -> None:
        upper = _rect(0, 100, 0, 10)
        lower = [[0, 14], [90, 14], [90, 10], [100, 10], [100, 20], [0, 20]]

        ring = union_polygon_group([upper, lower])

        assert _shape(ring).area == 2000 - 90 * 4

    def test_a_notch_in_one_piece_is_not_a_slit(self) -> None:
        notched = [[0, 0], [40, 0], [40, 8], [41, 8], [41, 0], [100, 0], [100, 10], [0, 10]]

        ring = union_polygon_group([notched, _rect(0, 100, 10, 20)])

        assert _shape(ring).area == 2000 - 8

    def test_a_notch_ending_a_pixel_from_another_piece_is_not_a_slit(self) -> None:
        # Both walls and the floor of the notch are the first piece's own outline;
        # the second piece is only near its floor, so the notch stays as drawn.
        notched = [[0, 0], [40, 0], [40, 9], [42, 9], [42, 0], [100, 0], [100, 10], [0, 10]]

        ring = union_polygon_group([notched, _rect(0, 100, 10, 20)])

        assert _shape(ring).area == 2000 - 18

    @pytest.mark.parametrize("pair", PAIRS["slit"], ids=lambda p: f"{p['page']}-{p['segmenter']}")
    def test_real_nearly_touching_lines_merge_without_a_crack(
        self, pair: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pieces = pair["pieces"]
        before = _without_slit_fill(monkeypatch, pieces)

        ring = union_polygon_group(pieces)

        shape = _shape(ring)
        assert _deepest_crack(before, pieces) >= 10, (
            "the fixture pair should crack without the fill"
        )
        assert _deepest_crack(ring, pieces) <= 5
        assert all(shape.buffer(0.6).covers(Polygon(piece)) for piece in pieces)
        # Only the inlets were filled, and any bay they sealed: nothing grows past
        # the outer outline of the old union's close.
        radius = SLIT_WIDTH_PX / 2
        closed = (
            Polygon(before).buffer(radius, join_style="mitre").buffer(-radius, join_style="mitre")
        )
        assert Polygon(closed.exterior).buffer(1.0).covers(shape)

    @pytest.mark.parametrize("pair", PAIRS["apart"], ids=lambda p: f"{p['page']}-{p['segmenter']}")
    def test_real_lines_further_apart_than_a_slit_merge_as_before(
        self, pair: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pieces = pair["pieces"]

        assert union_polygon_group(pieces) == _without_slit_fill(monkeypatch, pieces)

    @pytest.mark.parametrize("pair", PAIRS["slit"], ids=lambda p: f"{p['page']}-{p['segmenter']}")
    def test_a_real_line_split_and_rejoined_is_unchanged_by_the_fill(
        self, pair: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        line = pair["pieces"][0]
        xs = [point[0] for point in line]
        halves = list(split_at_x(line, (min(xs) + max(xs)) / 2, rtl=False))

        rejoined = union_polygon_group(halves)

        assert rejoined == _without_slit_fill(monkeypatch, halves)
        original = Polygon(line)
        assert _shape(rejoined).symmetric_difference(original).area / original.area < 0.03


class TestTidy:
    """Merge and split outputs go through ``tidy_ring`` at 0.5 px."""

    @pytest.mark.parametrize("pair", PAIRS["slit"], ids=lambda p: f"{p['page']}-{p['segmenter']}")
    def test_union_and_split_outputs_are_tidy(self, pair: dict) -> None:
        line = pair["pieces"][0]
        xs = [point[0] for point in line]
        left, right = split_at_x(line, (min(xs) + max(xs)) / 2, rtl=False)
        union = union_polygon_group(pair["pieces"])

        for ring in (left, right, union):
            assert tidy_ring(ring) == ring

    def test_collinear_run_left_by_a_cut_goes(self) -> None:
        slanted = [[0, 0], [50, 0.3], [100, 0], [100, 20], [0, 20]]

        assert union_polygon_group([slanted]) == [[0, 0], [100, 0], [100, 20], [0, 20]]


class TestSimplify:
    def test_only_duplicates_and_collinear_points_go(self) -> None:
        ring = [[0, 0], [5, 0], [5, 0], [10, 0], [10, 10], [7, 12], [0, 10], [0, 0]]

        assert simplify_ring(ring) == [[0, 0], [10, 0], [10, 10], [7, 12], [0, 10]]


class TestOffsetSplit:
    def test_left_to_right_offsets_measure_from_the_left_of_the_baseline(self) -> None:
        x = offset_cut_x(_rect(0, 200, 0, 40), [[50, 38], [150, 38]], 0.25, rtl=False)

        assert x == 75

    def test_right_to_left_offsets_measure_from_the_right(self) -> None:
        x = offset_cut_x(_rect(0, 200, 0, 40), [[50, 38], [150, 38]], 0.25, rtl=True)

        assert x == 125

    def test_without_a_baseline_the_outline_span_is_used(self) -> None:
        assert offset_cut_x(_rect(0, 200, 0, 40), [], 0.5, rtl=False) == 100

    def test_the_first_piece_is_the_left_one_for_ltr_and_the_right_one_for_rtl(self) -> None:
        left, right = split_at_x(_rect(0, 100, 0, 40), 30, rtl=False)
        rtl_first, rtl_second = split_at_x(_rect(0, 100, 0, 40), 30, rtl=True)

        assert max(point[0] for point in left) == 30
        assert min(point[0] for point in right) == 30
        assert (rtl_first, rtl_second) == (right, left)

    def test_a_cut_outside_the_outline_is_refused(self) -> None:
        with pytest.raises(CutError):
            split_at_x(_rect(0, 100, 0, 40), 140, rtl=False)


class TestLineSplit:
    def test_a_steep_cut_gives_two_pieces_left_first(self) -> None:
        first, second = split_by_line(_rect(0, 100, 0, 40), [50, 10], [50, 20], rtl=False)

        assert _shape(first).area + _shape(second).area == pytest.approx(4000)
        assert max(point[0] for point in first) == 50
        assert min(point[0] for point in second) == 50

    def test_a_steep_cut_on_rtl_text_puts_the_right_piece_first(self) -> None:
        first, _second = split_by_line(_rect(0, 100, 0, 40), [50, 10], [50, 20], rtl=True)

        assert min(point[0] for point in first) == 50

    def test_a_shallow_cut_puts_the_upper_piece_first(self) -> None:
        first, second = split_by_line(_rect(0, 100, 0, 40), [10, 20], [20, 20], rtl=True)

        assert max(point[1] for point in first) == 20
        assert min(point[1] for point in second) == 20

    def test_a_diagonal_corner_cut_still_stores_at_least_four_points(self) -> None:
        first, second = split_by_line(_rect(0, 100, 0, 40), [0, 20], [20, 0], rtl=False)

        assert len(first) >= 4 and len(second) >= 4

    def test_a_cut_that_misses_the_segment_is_refused(self) -> None:
        with pytest.raises(CutError, match="cross the segment once"):
            split_by_line(_rect(0, 100, 0, 40), [10, 60], [20, 60], rtl=False)

    def test_a_cut_through_a_u_shape_twice_is_refused(self) -> None:
        u_shape = [[0, 0], [10, 0], [10, 30], [90, 30], [90, 0], [100, 0], [100, 40], [0, 40]]

        with pytest.raises(CutError):
            split_by_line(u_shape, [0, 15], [100, 15], rtl=False)


class TestPieceBaseline:
    def test_the_baseline_is_clipped_to_a_side_by_side_piece(self) -> None:
        assert piece_baseline([[0, 38], [100, 38]], _rect(0, 30, 0, 40)) == [[0, 38], [30, 38]]

    def test_a_piece_the_baseline_does_not_run_through_gets_a_derived_one(self) -> None:
        upper = _rect(0, 100, 0, 20)

        baseline = piece_baseline([[0, 38], [100, 38]], upper)

        assert [point[1] for point in baseline] == [20, 20]


class TestReadsRtl:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("ܐܒܓܕ", True),  # Syriac
            ("שלום עולם", True),  # Hebrew
            ("مرحبا بالعالم", True),  # Arabic
            ("alpha beta", False),
            ("12 שלום", True),  # digits are weak, the first strong letter decides
            ("Fol. 3 ܐܒ", False),
            ("12 . ,", False),
            ("", False),
        ],
    )
    def test_the_first_strong_character_decides(self, text: str, expected: bool) -> None:
        assert reads_rtl(text) is expected


class TestHugeCoordinates:
    """Saved lines bound the point count but not the values; a merge must stay fast."""

    def test_a_crack_far_out_on_the_page_is_still_filled_quickly(self) -> None:
        far = 1_000_000_000
        upper = _rect(far, far + 100, far, far + 10)
        lower = [
            [far, far + 12],
            [far + 90, far + 12],
            [far + 90, far + 10],
            [far + 100, far + 10],
            [far + 100, far + 20],
            [far, far + 20],
        ]

        started = time.perf_counter()
        ring = union_polygon_group([upper, lower])

        assert time.perf_counter() - started < 2.0
        assert _shape(ring).area == 2000

    def test_a_crack_a_billion_pixels_long_is_left_and_the_merge_is_quick(self) -> None:
        far = 1_000_000_000
        upper = _rect(0, far, 0, 10)
        lower = [[0, 12], [far - 10, 12], [far - 10, 10], [far, 10], [far, 20], [0, 20]]

        started = time.perf_counter()
        ring = union_polygon_group([upper, lower])

        assert time.perf_counter() - started < 2.0
        assert _shape(ring).is_valid


def _comb(x0: float, offset: float, teeth: int = 60, pitch: float = 8, depth: float = 300):
    """A 10 px spine with ``teeth`` 3 px teeth rising ``depth`` above it (243 points)."""
    width = teeth * pitch
    points = [[x0, 10], [x0 + width, 10], [x0 + width, 0]]
    for index in reversed(range(teeth)):
        x = x0 + index * pitch + offset
        points += [[x + 3, 0], [x + 3, -depth], [x, -depth], [x, 0]]
    return [*points, [x0, 0]]


class TestSlitWorkBudget:
    """Slit filling spends a bounded amount per merge, whatever the selection."""

    def test_twenty_interlocking_combs_merge_quickly_into_a_valid_outline(self) -> None:
        # Ten pairs of combs whose teeth interleave 1 px apart: 1,200 open cracks,
        # each 600 px around, walled by two lines. Unbounded, this took 40 s.
        lines = []
        for pair in range(10):
            x0 = pair * 480
            lines += [_comb(x0, 1), _comb(x0, 5)]
        assert all(len(line) <= MAX_RING_POINTS and Polygon(line).is_valid for line in lines)

        started = time.perf_counter()
        ring = union_polygon_group(lines)

        assert time.perf_counter() - started < 1.0
        # Unfilled teeth push the outline over the point cap, so it comes back
        # simplified; what matters is a valid ring under the cap.
        assert _shape(ring).area > 0
        assert 4 <= len(ring) <= MAX_RING_POINTS
