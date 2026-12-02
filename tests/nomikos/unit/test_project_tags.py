"""The pure tag rules (ADR 0015): canonical keys, PAGE types, and spans following text."""

from __future__ import annotations

import uuid

import pytest

from backend.core.exceptions import ValidationError
from backend.project.application.tags import (
    DEFAULT_TAGS,
    InvalidTagNameError,
    TagKind,
    canonical_tag_key,
    join_text_tags,
    page_region_type,
    shift_text_tags,
    split_text_tags,
    tag_display_name,
    validate_text_tags,
)

A = str(uuid.UUID(int=1))
B = str(uuid.UUID(int=2))


def span(offset: int, length: int, tag_id: str = A) -> dict:
    return {"tag_id": tag_id, "offset": offset, "length": length}


# --- Canonical keys ---


@pytest.mark.parametrize("name", ["Page Number", "page_number ", "page-number", " PAGE__number"])
def test_spellings_of_one_tag_share_a_key(name: str) -> None:
    assert canonical_tag_key(name) == "page-number"


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("Nomen  Sacrum", "nomen-sacrum"),
        ("--drop  _ capital--", "drop-capital"),
        ("Straße", "strasse"),
        ("Ἀρχή", "ἀρχή"),
        ("éclat", "éclat"),
    ],
)
def test_canonical_key_examples(name: str, key: str) -> None:
    assert canonical_tag_key(name) == key


@pytest.mark.parametrize("name", ["Nomikos", "structure", "readingOrder", "SPLIT"])
def test_reserved_names_are_refused(name: str) -> None:
    with pytest.raises(InvalidTagNameError):
        canonical_tag_key(name)


@pytest.mark.parametrize("name", ["", "   ", "_-_", "a{b", "x;y", "key:value", "}", "x" * 65])
def test_invalid_names_are_refused(name: str) -> None:
    with pytest.raises(ValidationError):
        canonical_tag_key(name)


def test_display_name_is_trimmed_and_collapsed() -> None:
    assert tag_display_name("  Page \t Number ") == "Page Number"


def test_default_names_canonicalize_to_their_keys() -> None:
    for defaults in DEFAULT_TAGS.values():
        keys = [key for key, _, _ in defaults]
        assert len(set(keys)) == len(keys)
        for key, name, color in defaults:
            assert canonical_tag_key(name) == key
            assert color.startswith("#") and len(color) == 7
    assert "page-number" in {key for key, _, _ in DEFAULT_TAGS[TagKind.structure]}
    assert "nomen-sacrum" in {key for key, _, _ in DEFAULT_TAGS[TagKind.text]}


# --- PAGE region types ---


@pytest.mark.parametrize(
    ("key", "page_type"),
    [
        ("paragraph", "paragraph"),
        ("page-number", "page-number"),
        ("drop-capital", "drop-capital"),
        ("footnote-continued", "footnote-continued"),
        ("catchword", "catch-word"),
        ("catch-word", "catch-word"),
        ("signature", "signature-mark"),
        ("signature-mark", "signature-mark"),
        ("toc-entry", "TOC-entry"),
        ("gloss", None),
        ("illustration", None),
        ("person", None),
    ],
)
def test_page_region_type(key: str, page_type: str | None) -> None:
    assert page_region_type(key) == page_type


# --- Spans following an edit ---


def test_unchanged_text_keeps_spans_and_normalizes_them() -> None:
    spans = [span(4, 2, B), span(0, 3), span(0, 3)]
    assert shift_text_tags("abcdef", "abcdef", spans) == [span(0, 3), span(4, 2, B)]


def test_insert_inside_a_span_grows_it() -> None:
    # "Ihs" tagged; "Ie" typed after "I".
    assert shift_text_tags("Ihs xpc", "Iehs xpc", [span(0, 3)]) == [span(0, 4)]


def test_insert_at_a_span_end_does_not_join_it() -> None:
    assert shift_text_tags("abc def", "abcX def", [span(0, 3)]) == [span(0, 3)]


def test_insert_at_a_span_start_does_not_join_it_and_moves_it() -> None:
    assert shift_text_tags("abc def", "abc Xdef", [span(4, 3)]) == [span(5, 3)]


def test_spans_before_and_after_an_edit() -> None:
    spans = [span(0, 2), span(6, 3, B)]
    assert shift_text_tags("ab cd efg", "ab XXXX efg", spans) == [span(0, 2), span(8, 3, B)]


def test_deletion_covering_a_span_drops_it() -> None:
    assert shift_text_tags("one two six", "one six", [span(4, 3)]) == []
    assert shift_text_tags("abcdefgh", "ah", [span(2, 3), span(0, 1, B)]) == [span(0, 1, B)]


def test_deleting_exactly_a_span_drops_it() -> None:
    assert shift_text_tags("ab cd ef", "ab  ef", [span(3, 2)]) == []


def test_replacement_inside_a_span_keeps_it_over_the_new_text() -> None:
    # The whole edit lies inside the span, so the replacement joins it.
    assert shift_text_tags("xabcdx", "xaZZZdx", [span(1, 4)]) == [span(1, 5)]


def test_replacement_overlapping_a_span_end_shrinks_it() -> None:
    # Span "cdef" (2..6); "efgh" replaced by "XY": "cd" survives.
    assert shift_text_tags("abcdefghij", "abcdXYij", [span(2, 4)]) == [span(2, 2)]


def test_replacement_overlapping_a_span_start_shrinks_and_moves_it() -> None:
    # Span "efgh" (4..8); "cdef" replaced by "X": "gh" survives, after the "X".
    assert shift_text_tags("abcdefghij", "abXghij", [span(4, 4)]) == [span(3, 2)]


def test_non_bmp_characters_count_as_one_code_point() -> None:
    old = "a\U0001f600b cd"
    new = "a\U0001f600\U0001f600b cd"
    # Span over "cd" moves by one code point (not two UTF-16 units).
    assert shift_text_tags(old, new, [span(4, 2), span(0, 3, B)]) == [
        span(0, 4, B),
        span(5, 2),
    ]


def test_shift_to_empty_text_drops_everything() -> None:
    assert shift_text_tags("abc", "", [span(0, 3), span(1, 1)]) == []


# --- Validating what a client sends ---


def test_validate_normalizes_order_and_duplicates() -> None:
    spans = [span(3, 1, B), span(0, 2), span(0, 2)]
    assert validate_text_tags("abcd", spans, {uuid.UUID(A), B}) == [span(0, 2), span(3, 1, B)]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (span(-1, 1), "offset"),
        (span(0, 0), "length"),
        (span(3, 2), "past the end"),
        (span(0, 1, str(uuid.uuid4())), "not a text tag"),
    ],
)
def test_validate_names_the_bad_span(bad: dict, message: str) -> None:
    with pytest.raises(ValidationError) as raised:
        validate_text_tags("abcd", [span(0, 1), bad], {A})
    assert "text_tags[1]" in str(raised.value)
    assert message in str(raised.value)


def test_validate_counts_code_points() -> None:
    text = "\U0001f600\U0001f600"
    assert validate_text_tags(text, [span(1, 1)], {A}) == [span(1, 1)]
    with pytest.raises(ValidationError):
        validate_text_tags(text, [span(1, 2)], {A})


def test_shift_replacement_starting_at_a_span_start_does_not_join_it() -> None:
    # Mirrors textSpans.ts: only the right side survives, after the inserted text.
    assert shift_text_tags("ab cdef", "ab Xdef", [span(3, 4)]) == [span(4, 3)]


def test_shift_replacing_exactly_a_span_drops_it() -> None:
    assert shift_text_tags("ab cd ef", "ab XYZ ef", [span(3, 2)]) == []


# --- Spans through a caret split and a merge (ADR 0014) ---


def _s(tag: str, offset: int, length: int) -> dict:
    return {"tag_id": tag, "offset": offset, "length": length}


def test_split_partitions_spans_at_the_cut_and_skips_the_trimmed_space() -> None:
    text = "alpha beta gamma"
    first, second = split_text_tags(
        text, 10, [_s("a", 0, 5), _s("c", 6, 7), _s("b", 11, 5), _s("s", 10, 1)]
    )
    assert first == [_s("a", 0, 5), _s("c", 6, 4)]
    # The space at 10 is trimmed off both pieces, so a span of only it is gone.
    assert second == [_s("c", 0, 2), _s("b", 0, 5)]


def test_split_counts_code_points() -> None:
    first, second = split_text_tags("𝔄b cd", 2, [_s("x", 0, 5)])
    assert first == [_s("x", 0, 2)]
    assert second == [_s("x", 0, 2)]


def test_join_moves_spans_by_each_piece_start_and_strip() -> None:
    joined = join_text_tags(
        [("alpha", [_s("p", 1, 3)]), ("  beta ", [_s("q", 0, 4), _s("r", 2, 4)]), ("g", [])]
    )
    # "alpha beta g": the second piece starts at 6, its two leading spaces dropped.
    assert joined == [_s("p", 1, 3), _s("q", 6, 2), _s("r", 6, 4)]
