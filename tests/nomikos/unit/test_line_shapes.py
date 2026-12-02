"""Union and cut geometry behind the editor's manual merge and split (ADR 0014)."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

from backend.annotation.application.line_shapes import (
    MAX_RING_POINTS,
    CutError,
    offset_cut_x,
    piece_baseline,
    reads_rtl,
    simplify_ring,
    split_at_x,
    split_by_line,
    union_polygon_group,
)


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
