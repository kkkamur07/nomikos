"""Tag output in the PAGE XML export (ADR 0015), without a database.

The renderer takes a ``{tag_id: key}`` mapping, so the tag lookup is a separate
async step and everything here drives ``_export_part_lines`` directly.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4
from xml.etree.ElementTree import fromstring

from backend.annotation.application.page_xml_export_service import PageXmlExportService
from backend.annotation.application.page_xml_validation import (
    PAGE_XML_NAMESPACE,
    validate_page_xml,
)
from backend.document.infrastructure.orm_models import (
    LineGeometryKind,
    LineSource,
    TranscriptionKind,
)

NS = {"p": PAGE_XML_NAMESPACE}
BOX = {"points": [[0, 0], [100, 0], [100, 50], [0, 50]]}


def _line(text="alpha beta", *, tag_id=None, text_tags=None, block_id=None):
    row = SimpleNamespace(
        text=text,
        text_tags=text_tags,
        transcription=SimpleNamespace(kind=TranscriptionKind.ground_truth),
    )
    return SimpleNamespace(
        id=uuid4(),
        points=[[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]],
        mask=None,
        baseline={"points": [[2.0, 7.0], [18.0, 7.0]]},
        source=LineSource.manual,
        kind=LineGeometryKind.polygon,
        block_id=block_id,
        manual_geometry=False,
        tag_id=tag_id,
        transcriptions=[row],
    )


def _block(order=0, tag_id=None):
    return SimpleNamespace(id=uuid4(), order=order, box=BOX, tag_id=tag_id)


def _render(blocks, lines, tag_keys=None):
    part = SimpleNamespace(id=uuid4(), width=640, height=480, image_key="p.webp")
    service = PageXmlExportService.__new__(PageXmlExportService)
    xml, _ = service._export_part_lines(
        part, blocks, lines, image_filename="p.webp", image_size=None, tag_keys=tag_keys
    )
    return fromstring(xml), xml  # noqa: S314 - XML produced by this test


def _two_blocks(tag_id=None):
    first, second = _block(0, tag_id), _block(1)
    lines = [_line(block_id=first.id), _line(block_id=second.id)]
    return [first, second], lines


def test_tagged_region_with_a_page_type() -> None:
    tag = uuid4()
    blocks, lines = _two_blocks(tag)

    root, xml = _render(blocks, lines, {tag: "catchword"})

    first, second = root.findall(".//p:TextRegion", NS)
    assert first.get("type") == "catch-word"
    assert first.get("custom") == "structure {type:catchword;}"
    assert second.get("type") == "paragraph"
    assert second.get("custom") is None
    assert validate_page_xml(xml).ok


def test_tagged_region_without_a_page_type_omits_type() -> None:
    tag = uuid4()
    blocks, lines = _two_blocks(tag)

    root, xml = _render(blocks, lines, {tag: "gloss"})

    first = root.findall(".//p:TextRegion", NS)[0]
    assert first.get("type") is None
    assert first.get("custom") == "structure {type:gloss;}"
    assert validate_page_xml(xml).ok


def test_single_block_page_keeps_the_block_tag() -> None:
    tag = uuid4()
    block = _block(0, tag)

    root, _ = _render([block], [_line(block_id=block.id)], {tag: "heading"})

    region = root.find(".//p:TextRegion", NS)
    assert region.get("type") == "heading"
    assert region.get("custom") == "structure {type:heading;}"


def test_tagged_line_appends_structure_after_the_nomikos_chunk() -> None:
    tag = uuid4()

    root, xml = _render([], [_line(tag_id=tag)], {tag: "heading"})

    line = root.find(".//p:TextLine", NS)
    assert line.get("custom") == (
        "nomikos {source:manual; kind:polygon;} structure {type:heading;}"
    )
    assert validate_page_xml(xml).ok


def test_spans_are_ordered_by_offset_length_then_key() -> None:
    a, b, c = uuid4(), uuid4(), uuid4()
    spans = [
        {"tag_id": str(b), "offset": 6, "length": 4},
        {"tag_id": str(c), "offset": 0, "length": 5},
        {"tag_id": str(a), "offset": 0, "length": 5},
        {"tag_id": str(a), "offset": 0, "length": 2},
        {"tag_id": str(a), "offset": 6, "length": 1},
    ]

    root, xml = _render([], [_line(text_tags=spans)], {a: "person", b: "place", c: "abbrev"})

    custom = root.find(".//p:TextLine", NS).get("custom")
    assert custom == (
        "nomikos {source:manual; kind:polygon;} "
        "person {offset:0; length:2;} abbrev {offset:0; length:5;} "
        "person {offset:0; length:5;} person {offset:6; length:1;} "
        "place {offset:6; length:4;}"
    )
    assert validate_page_xml(xml).ok


def test_bad_spans_are_skipped() -> None:
    a = uuid4()
    spans = [
        {"tag_id": str(uuid4()), "offset": 0, "length": 2},  # unknown tag
        {"tag_id": str(a), "offset": 8, "length": 5},  # past the end
        {"tag_id": str(a), "offset": -1, "length": 2},
        {"tag_id": str(a), "offset": 0, "length": 0},
        {"tag_id": "not-a-uuid", "offset": 0, "length": 1},
        {"offset": 0, "length": 1},
        {"tag_id": str(a), "offset": 1, "length": 3},
    ]

    root, _ = _render([], [_line(text_tags=spans)], {a: "person"})

    assert root.find(".//p:TextLine", NS).get("custom") == (
        "nomikos {source:manual; kind:polygon;} person {offset:1; length:3;}"
    )


def test_span_offsets_follow_the_stripped_text_that_is_written() -> None:
    a = uuid4()
    # Stored "  alpha beta ": 'beta' is at code points 8..12. Written text is
    # "alpha beta", where it sits at 6..10. A span over the stripped edge is clipped.
    spans = [
        {"tag_id": str(a), "offset": 8, "length": 4},
        {"tag_id": str(a), "offset": 0, "length": 4},
        {"tag_id": str(a), "offset": 0, "length": 2},
    ]

    root, _ = _render([], [_line("  alpha beta ", text_tags=spans)], {a: "person"})

    text = root.find(".//p:TextLine/p:TextEquiv/p:Unicode", NS).text
    custom = root.find(".//p:TextLine", NS).get("custom")
    assert text == "alpha beta"
    assert text[6:10] == "beta"
    assert "person {offset:0; length:2;}" in custom
    assert "person {offset:6; length:4;}" in custom
    assert custom.count("person") == 2


def test_untagged_output_is_unchanged() -> None:
    blocks, lines = _two_blocks()

    root, xml = _render(blocks, lines, {})

    regions = root.findall(".//p:TextRegion", NS)
    assert [r.attrib.get("type") for r in regions] == ["paragraph", "paragraph"]
    assert all("custom" not in r.attrib for r in regions)
    for line in root.findall(".//p:TextLine", NS):
        assert line.get("custom") == "nomikos {source:manual; kind:polygon;}"
    assert validate_page_xml(xml).ok


# --- Validation ---


def _page(region_custom="", line_custom="nomikos {source:manual; kind:polygon;}"):
    return (
        f'<PcGts xmlns="{PAGE_XML_NAMESPACE}"><Page imageFilename="p.webp">'
        f'<TextRegion id="r" custom="{region_custom}"><Coords points="0,0 9,0 9,9 0,9"/>'
        f'<TextLine id="l" custom="{line_custom}">'
        '<Coords points="0,0 9,0 9,9 0,9"/><Baseline points="1,5 8,5"/>'
        "<TextEquiv><Unicode>x</Unicode></TextEquiv></TextLine>"
        "</TextRegion></Page></PcGts>"
    )


def test_validation_accepts_a_structure_type_chunk() -> None:
    assert validate_page_xml(
        _page("structure {type:x;}", "a {offset:0; length:1;} a {offset:0; length:1;}")
    ).ok


def test_validation_rejects_other_structure_bodies_and_reading_order() -> None:
    for bad in (
        "structure {foo:bar;}",
        "structure {type:a; extra:b;}",
        "structure {type:;}",
        "structure {}",
        "readingOrder {index:0;}",
        "split {x:1;}",
    ):
        assert not validate_page_xml(_page(bad)).ok, bad
