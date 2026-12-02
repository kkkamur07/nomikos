"""PAGE XML (2019-07-15) and plain text for one transcribed page.

A minimal writer on the standard library: regions with their lines, line
polygons and baselines, the text each line got, and a reading order. Text is
written exactly as the model returned it; a right-to-left script is not
reordered here, so what a reader sees is what the recognizer emitted.

Coordinates in PAGE are non-negative integers, so points are rounded and
clamped at zero. Element ids are generated (`r1`, `r1l1`) rather than copied
from the segmenter, because those ids are not guaranteed to be valid XML ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from xml.etree import ElementTree as ET

from nomikos_inference.contracts.segment import SegmentRunResponse

PAGE_NAMESPACE = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
PAGE_SCHEMA = f"{PAGE_NAMESPACE} {PAGE_NAMESPACE}/pagecontent.xsd"
XSI_NAMESPACE = "http://www.w3.org/2001/XMLSchema-instance"


@dataclass(frozen=True)
class PageLine:
    points: list[list[float]]
    baseline: list[list[float]]
    text: str | None


@dataclass(frozen=True)
class PageRegion:
    points: list[list[float]]
    lines: list[PageLine]


def _points(raw: object) -> list[list[float]]:
    if isinstance(raw, dict):
        raw = raw.get("points")
    if not isinstance(raw, list):
        return []
    return [[float(point[0]), float(point[1])] for point in raw if len(point) == 2]


def _bounds(polygons: Sequence[list[list[float]]]) -> list[list[float]]:
    xs = [point[0] for polygon in polygons for point in polygon]
    ys = [point[1] for polygon in polygons for point in polygon]
    if not xs:
        return []
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def page_regions(segment: SegmentRunResponse, texts: Sequence[str | None]) -> list[PageRegion]:
    """Lines grouped into their regions, both in reading order.

    ``texts`` is aligned with ``segment.lines`` by index. A line whose block is
    missing from the response lands in one extra region after the others, so no
    line is ever dropped from the output.
    """
    if len(texts) != len(segment.lines):
        raise ValueError("one text entry is needed per segmented line")

    by_block: dict[str | None, list[tuple[int, PageLine]]] = {}
    known = {block.external_id for block in segment.blocks}
    for line, text in zip(segment.lines, texts, strict=True):
        key = line.block_external_id if line.block_external_id in known else None
        page_line = PageLine(_points(line.points), _points(line.baseline), text)
        by_block.setdefault(key, []).append((line.order, page_line))

    regions: list[PageRegion] = []
    for block in sorted(segment.blocks, key=lambda item: item.order):
        members = [line for _, line in sorted(by_block.get(block.external_id, []), key=_first)]
        if members:
            box = _points(block.box) or _bounds([line.points for line in members])
            regions.append(PageRegion(box, members))
    orphans = [line for _, line in sorted(by_block.get(None, []), key=_first)]
    if orphans:
        regions.append(PageRegion(_bounds([line.points for line in orphans]), orphans))
    return regions


def _first(item: tuple[int, PageLine]) -> int:
    return item[0]


def _coords(points: list[list[float]]) -> str:
    return " ".join(f"{max(0, round(x))},{max(0, round(y))}" for x, y in points)


def page_xml(
    regions: Sequence[PageRegion],
    *,
    image_filename: str,
    image_width: int,
    image_height: int,
    creator: str,
    now: datetime | None = None,
) -> bytes:
    ET.register_namespace("", PAGE_NAMESPACE)
    ET.register_namespace("xsi", XSI_NAMESPACE)

    def tag(name: str) -> str:
        return f"{{{PAGE_NAMESPACE}}}{name}"

    stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%S")
    root = ET.Element(tag("PcGts"), {f"{{{XSI_NAMESPACE}}}schemaLocation": PAGE_SCHEMA})
    metadata = ET.SubElement(root, tag("Metadata"))
    ET.SubElement(metadata, tag("Creator")).text = creator
    ET.SubElement(metadata, tag("Created")).text = stamp
    ET.SubElement(metadata, tag("LastChange")).text = stamp

    page = ET.SubElement(
        root,
        tag("Page"),
        {
            "imageFilename": image_filename,
            "imageWidth": str(image_width),
            "imageHeight": str(image_height),
        },
    )
    if regions:
        order = ET.SubElement(page, tag("ReadingOrder"))
        group = ET.SubElement(order, tag("OrderedGroup"), {"id": "ro1"})
        for index in range(len(regions)):
            ET.SubElement(
                group,
                tag("RegionRefIndexed"),
                {"index": str(index), "regionRef": f"r{index + 1}"},
            )

    for region_index, region in enumerate(regions, start=1):
        region_id = f"r{region_index}"
        region_element = ET.SubElement(
            page,
            tag("TextRegion"),
            {"id": region_id, "custom": f"readingOrder {{index:{region_index - 1};}}"},
        )
        ET.SubElement(region_element, tag("Coords"), {"points": _coords(region.points)})
        for line_index, line in enumerate(region.lines, start=1):
            line_element = ET.SubElement(
                region_element,
                tag("TextLine"),
                {
                    "id": f"{region_id}l{line_index}",
                    "custom": f"readingOrder {{index:{line_index - 1};}}",
                },
            )
            ET.SubElement(line_element, tag("Coords"), {"points": _coords(line.points)})
            if len(line.baseline) >= 2:
                ET.SubElement(line_element, tag("Baseline"), {"points": _coords(line.baseline)})
            if line.text is not None:
                equiv = ET.SubElement(line_element, tag("TextEquiv"))
                ET.SubElement(equiv, tag("Unicode")).text = line.text

    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def plain_text(regions: Sequence[PageRegion]) -> str:
    """One line of text per segmented line, in reading order; empty when it failed."""
    lines = [line.text or "" for region in regions for line in region.lines]
    return "\n".join(lines) + ("\n" if lines else "")


__all__ = [
    "PAGE_NAMESPACE",
    "PageLine",
    "PageRegion",
    "page_regions",
    "page_xml",
    "plain_text",
]
