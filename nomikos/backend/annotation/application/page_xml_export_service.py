"""PAGE XML export for page geometry and approved transcription.

Two shapes come out of here. The bare XML is what an API caller who already
holds the page image wants. The *bundle* is what a person clicking "download"
wants: a zip of the XML next to the full-resolution page image it describes,
with the XML's ``imageFilename`` pointing at that sibling file, so Transkribus,
eScriptorium, Aletheia and friends open it as one unit with nothing to relink.

The geometry the two elements carry is resolved in
:mod:`backend.annotation.application.page_xml_geometry`: ``Coords`` is the line
polygon, ``Baseline`` is a left-to-right polyline, and a line with no stored
baseline gets one derived and says so in its ``custom`` string. Until 2026-09-18
this file wrote the mask polygon into ``Baseline``, which made every export
unusable as segmenter training data (docs/inference/training-data-loop.md).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from io import BytesIO
from typing import NamedTuple
from uuid import UUID
from xml.etree.ElementTree import Element, QName, SubElement, register_namespace, tostring
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.annotation.application.line_geometry import geometry_points
from backend.annotation.application.page_xml_geometry import (
    LineExportGeometry,
    quantize_polygon,
    resolve_line_geometry,
)
from backend.core.exceptions import NotFoundError
from backend.document.application.document_service import DocumentService
from backend.document.infrastructure.document_repository import DocumentRepository
from backend.document.infrastructure.media_store import read_image_size
from backend.document.infrastructure.orm_models import (
    Block,
    Document,
    DocumentPart,
    Line,
    LineSource,
    TranscriptionKind,
)
from backend.project.application.tags import page_region_type
from backend.project.infrastructure.orm_models import ProjectTag
from backend.users.infrastructure.orm_models import User

PAGE_XML_NAMESPACE = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
PAGE_XML_SCHEMA = (
    "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15 "
    "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15/pagecontent.xsd"
)
XSI_NAMESPACE = "http://www.w3.org/2001/XMLSchema-instance"

register_namespace("", PAGE_XML_NAMESPACE)
register_namespace("xsi", XSI_NAMESPACE)

# Image suffixes a stored part may carry. Anything else is written out as-is but
# under a neutral extension so the zip never pretends to know what it holds.
_IMAGE_SUFFIXES = frozenset({"png", "jpg", "gif", "webp"})


class PageLineCounts(NamedTuple):
    """What one exported page is made of, for a training set's manifest.

    ``derived_baseline`` is the number that decides whether a page is worth
    training a *segmenter* on: those lines carry a baseline this platform invented
    from the polygon, not one anybody measured or corrected.
    """

    total: int = 0
    kraken: int = 0
    model: int = 0
    manual: int = 0
    manual_geometry: int = 0
    derived_baseline: int = 0
    ground_truth: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self._asdict())


class PageXmlBundle(NamedTuple):
    """A page's PAGE XML and the image it describes, named to sit side by side."""

    stem: str
    xml: bytes
    image_filename: str
    image: bytes
    line_counts: PageLineCounts = PageLineCounts()

    @property
    def xml_filename(self) -> str:
        return f"{self.stem}.xml"

    @property
    def zip_filename(self) -> str:
        return f"{self.stem}.zip"

    def to_zip(self) -> bytes:
        """Zip both files at the archive root.

        The XML deflates well; the image is already a compressed raster, so it is
        stored rather than deflated - re-compressing a lossless WebP costs CPU for
        no size win, and this runs per download.
        """
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr(self.xml_filename, self.xml, compress_type=ZIP_DEFLATED)
            archive.writestr(self.image_filename, self.image, compress_type=ZIP_STORED)
        return buffer.getvalue()


class PageXmlExportService:
    def __init__(
        self,
        *,
        documents: DocumentRepository | None = None,
        document_service: DocumentService | None = None,
    ) -> None:
        self._documents = documents or DocumentRepository()
        self._document_service = document_service or DocumentService()

    # --- Member routes ---

    async def export_part(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
    ) -> bytes:
        document, part = await self._member_part(session, user, project_id, document_id, part_id)
        return await self._render_xml(session, document, part)

    async def export_part_bundle(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
    ) -> PageXmlBundle:
        document, part = await self._member_part(session, user, project_id, document_id, part_id)
        return await self._render_bundle(session, document, part)

    # --- Public routes ---

    async def export_part_public(
        self,
        session: AsyncSession,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        *,
        token: str | None = None,
    ) -> bytes:
        context = await self._document_service.get_published_part_context(
            session, project_id, document_id, part_id, token=token
        )
        return await self._render_xml(session, context.document, context.part)

    async def export_part_bundle_public(
        self,
        session: AsyncSession,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        *,
        token: str | None = None,
    ) -> PageXmlBundle:
        context = await self._document_service.get_published_part_context(
            session, project_id, document_id, part_id, token=token
        )
        return await self._render_bundle(session, context.document, context.part)

    # --- Shared ---

    async def _member_part(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
    ) -> tuple[Document, DocumentPart]:
        document = await self._document_service.get_document(session, user, project_id, document_id)
        part = await self._documents.get_part(session, part_id)
        if part is None or part.document_id != document.id:
            raise NotFoundError("Part not found")
        return document, part

    async def _render_xml(
        self, session: AsyncSession, document: Document, part: DocumentPart
    ) -> bytes:
        stem = await self._stem(session, document, part)
        blocks = await self._documents.list_part_blocks(session, part.id)
        lines = await self._documents.list_part_lines(session, part.id)
        tag_keys = await _load_tag_keys(session, blocks, lines)
        xml, _ = self._export_part_lines(
            part,
            blocks,
            lines,
            image_filename=_image_filename(stem, part),
            image_size=None,
            tag_keys=tag_keys,
        )
        return xml

    async def _render_bundle(
        self, session: AsyncSession, document: Document, part: DocumentPart
    ) -> PageXmlBundle:
        stem = await self._stem(session, document, part)
        image_filename = _image_filename(stem, part)
        blocks = await self._documents.list_part_blocks(session, part.id)
        lines = await self._documents.list_part_lines(session, part.id)
        # The full-resolution stored object, not a thumbnail: ``width=None`` is the
        # same read the editor canvas makes, so the coordinates in the XML land on
        # exactly the pixels in the zip.
        image = await self._document_service.parts.read_part_bytes(part, width=None)
        image_size: tuple[int, int] | None = None
        if part.width is None or part.height is None:
            # PAGE requires imageWidth/imageHeight. A legacy part without persisted
            # dimensions already has its bytes in hand here, so read the header rather
            # than ship an XML that schema validators reject.
            image_size = await asyncio.to_thread(read_image_size, image)
        tag_keys = await _load_tag_keys(session, blocks, lines)
        xml, counts = self._export_part_lines(
            part,
            blocks,
            lines,
            image_filename=image_filename,
            image_size=image_size,
            tag_keys=tag_keys,
        )
        return PageXmlBundle(
            stem=stem,
            xml=xml,
            image_filename=image_filename,
            image=image,
            line_counts=counts,
        )

    async def _stem(self, session: AsyncSession, document: Document, part: DocumentPart) -> str:
        page_number = await self._documents.part_page_number(session, part)
        return export_file_stem(document.name, page_number)

    def _export_part_lines(
        self,
        part: DocumentPart,
        blocks: list[Block],
        lines: list[Line],
        *,
        image_filename: str,
        image_size: tuple[int, int] | None,
        tag_keys: Mapping[UUID, str] | None = None,
    ) -> tuple[bytes, PageLineCounts]:
        tag_keys = tag_keys or {}
        root = Element(
            _page_tag("PcGts"),
            {
                _xsi_tag("schemaLocation"): PAGE_XML_SCHEMA,
                "pcGtsId": f"pcgts_{part.id}",
            },
        )
        metadata = SubElement(root, _page_tag("Metadata"))
        SubElement(metadata, _page_tag("Creator")).text = "Nomikos"
        SubElement(metadata, _page_tag("Created")).text = datetime.now(UTC).isoformat()

        width, height = image_size if image_size is not None else (part.width, part.height)
        page_attrs = {"imageFilename": image_filename}
        if width is not None:
            page_attrs["imageWidth"] = str(width)
        if height is not None:
            page_attrs["imageHeight"] = str(height)
        page = SubElement(root, _page_tag("Page"), page_attrs)

        grouped = _group_lines_by_region(part, blocks, lines)
        # PAGE 2019-07-15 fixes the order of ``Page``'s children: ``ReadingOrder``
        # comes before any region, so it is written first even though the regions
        # it refers to do not exist yet.
        if len(grouped) > 1:
            _append_reading_order(page, [region_id for region_id, _ in grouped])

        bounds = (width, height) if width is not None and height is not None else None
        counts = PageLineCounts()
        for (region_id, region_lines), block, tag_block in zip(
            grouped, _blocks_for(grouped, blocks), _tag_blocks_for(grouped, blocks), strict=True
        ):
            region_attrs = {"id": region_id, "type": "paragraph"}
            region_key = _tag_key(tag_block, tag_keys)
            if region_key is not None:
                page_type = page_region_type(region_key)
                if page_type is None:
                    # No PAGE vocabulary word for it: leave ``type`` out so a reader
                    # falls back to the ``structure`` custom written below.
                    del region_attrs["type"]
                else:
                    region_attrs["type"] = page_type
                region_attrs["custom"] = _structure_custom(region_key)
            region = SubElement(page, _page_tag("TextRegion"), region_attrs)
            geometries = [resolve_line_geometry(line, bounds=bounds) for line in region_lines]
            # ``Coords`` first: PAGE fixes the order of a TextRegion's children, and
            # kraken drops a region that has none at all, which would make a
            # two-column page read back as zero regions.
            SubElement(
                region,
                _page_tag("Coords"),
                {"points": _points(_region_polygon(block, geometries, bounds))},
            )
            for line, geometry in zip(region_lines, geometries, strict=True):
                counts = self._append_text_line(region, line, geometry, counts, tag_keys)

        return tostring(root, encoding="utf-8", xml_declaration=True), counts

    def _append_text_line(
        self,
        region: Element,
        line: Line,
        geometry: LineExportGeometry,
        counts: PageLineCounts,
        tag_keys: Mapping[UUID, str] | None = None,
    ) -> PageLineCounts:
        tag_keys = tag_keys or {}
        values = [f"source:{line.source.value}", f"kind:{line.kind.value}"]
        if geometry.baseline_derived:
            # The one claim in this file a trainer must be able to distrust. A
            # derived baseline is a guess from the polygon, so it is labelled here
            # rather than left to look like a measurement.
            values.append("baseline:derived")
        text_line = SubElement(
            region,
            _page_tag("TextLine"),
            {"id": f"line_{line.id}", "custom": _line_custom(values, line, tag_keys)},
        )
        SubElement(text_line, _page_tag("Coords"), {"points": _points(geometry.coords)})
        if geometry.baseline:
            SubElement(text_line, _page_tag("Baseline"), {"points": _points(geometry.baseline)})

        text = _ground_truth_text(line)
        text_equiv = SubElement(text_line, _page_tag("TextEquiv"))
        SubElement(text_equiv, _page_tag("Unicode")).text = text

        return PageLineCounts(
            total=counts.total + 1,
            kraken=counts.kraken + (line.source is LineSource.kraken),
            model=counts.model + (line.source is LineSource.model),
            manual=counts.manual + (line.source is LineSource.manual),
            manual_geometry=counts.manual_geometry + bool(getattr(line, "manual_geometry", False)),
            derived_baseline=counts.derived_baseline + geometry.baseline_derived,
            ground_truth=counts.ground_truth + bool(text),
        )


def export_file_stem(document_name: str, page_number: int) -> str:
    """``<Document_name>_page_<n>``: the stem every file of one page export shares.

    The same recipe the web client uses for the file it saves, so the archive, the XML
    and the image inside it all read as one thing on disk. Characters no common
    filesystem accepts are dropped, runs of whitespace collapse to one underscore, and
    the document part is capped so a long title cannot push the name past path limits.
    Non-ASCII letters stay: a Greek title is a Greek title.
    """
    safe = _UNSAFE_FILENAME_CHARS.sub("", document_name).strip()
    safe = re.sub(r"\s+", "_", safe)[:_MAX_STEM_DOCUMENT_CHARS].rstrip("._")
    return f"{safe or 'document'}_page_{page_number}"


# Path separators, the characters Windows refuses, and the Unicode Cc (control) block.
_UNSAFE_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f-\x9f]+')
_MAX_STEM_DOCUMENT_CHARS = 80


def _image_filename(stem: str, part: DocumentPart) -> str:
    """The name the page image carries next to the XML.

    A basename, never the storage key: PAGE's ``imageFilename`` is resolved relative
    to the XML file by every consumer, and the storage key is an internal address
    that means nothing outside this platform.
    """
    suffix = part.image_key.rsplit(".", 1)[-1].lower() if "." in part.image_key else ""
    if suffix == "jpeg":
        suffix = "jpg"
    return f"{stem}.{suffix if suffix in _IMAGE_SUFFIXES else 'img'}"


def _page_tag(name: str) -> str:
    return str(QName(PAGE_XML_NAMESPACE, name))


def _xsi_tag(name: str) -> str:
    return str(QName(XSI_NAMESPACE, name))


def _points(points: list[list[int]]) -> str:
    """A PAGE ``points`` attribute: whole pixels, always.

    ``PointsType`` in the schema is a list of integer pairs, and kraken's
    ``parse_page_coords`` calls ``int()`` on each component, so one ``330.52``
    makes the file unreadable rather than slightly imprecise. The rounding itself
    happens in ``page_xml_geometry``, where the invariants it can break are kept;
    this is the guard that nothing reaches the attribute without it.
    """
    return " ".join(f"{round(point[0])},{round(point[1])}" for point in points)


#: The tag every ``custom`` string this exporter writes lives under.
#:
#: PAGE says nothing about what goes in ``custom``; the de-facto grammar is
#: Transkribus's ``tag {key:value; key:value;} tag2 {...}``, and kraken's
#: ``parse_page_custom`` implements exactly that, splitting on ``}`` and then on
#: ``{``. A bare ``source:manual; kind:polygon`` has no braces, so that split
#: raises and the whole file fails to load. Our keys sit under our own tag name
#: so that they cannot collide with the two tags kraken gives meaning to.
_CUSTOM_TAG = "nomikos"


def _custom(values: list[str]) -> str:
    """``nomikos {source:manual; kind:polygon;}`` - the grammar kraken can parse.

    The base chunk every line carries. Two more chunk kinds are appended, and only
    when a human tagged the element (ADR 0015):

    * ``structure {type:<key>;}``: kraken reads this as the line or region class,
      so it is emitted exactly when somebody tagged the element with a structure
      tag, never as a default. An untagged element writes no ``structure`` at all
      (kraken's ``_get_type`` then returns ``default`` by itself).
    * ``<key> {offset:N; length:M;}``: one per inline text span, the Transkribus
      convention for a tagged stretch of characters.

    ``readingOrder {index:N;}`` stays unwritten: it duplicates the PAGE
    ``ReadingOrder`` element we already write, and at line level kraken 7.1.1
    cannot act on it anyway (it tests ``'index' not in reg_cus['readingOrder']``
    against a list of dicts, which is always true, so the branch only logs).
    """
    body = "".join(f"{value}; " for value in values).rstrip()
    return f"{_CUSTOM_TAG} {{{body}}}"


def _structure_custom(key: str) -> str:
    return f"structure {{type:{key};}}"


def _tag_key(element: object, tag_keys: Mapping[UUID, str]) -> str | None:
    tag_id = getattr(element, "tag_id", None)
    return tag_keys.get(tag_id) if tag_id is not None else None


def _tag_blocks_for(
    grouped: list[tuple[str, list[Line]]], blocks: list[Block]
) -> list[Block | None]:
    """Like ``_blocks_for``, but a one-block page keeps its block for tagging.

    The single region of a one-block page is named after the part, so the lookup
    by region id misses its block; its tag still belongs on that region.
    """
    if len(blocks) == 1 and len(grouped) == 1:
        return [blocks[0]]
    return _blocks_for(grouped, blocks)


def _ground_truth_row(line: Line) -> object | None:
    for transcription in line.transcriptions:
        if transcription.transcription.kind == TranscriptionKind.ground_truth:
            return transcription
    return None


def _span_chunks(line: Line, tag_keys: Mapping[UUID, str]) -> list[str]:
    """``<key> {offset:N; length:M;}`` per valid inline span, in a stable order.

    Span offsets are code points of the stored ground-truth text, but the exporter
    writes ``text.strip()``, so every offset is shifted by the leading whitespace
    removed and a span reaching into the stripped edge is clipped to the written
    string. Spans with an unknown tag, a malformed range, or no characters left
    inside the written text are skipped.
    """
    row = _ground_truth_row(line)
    raw_spans = getattr(row, "text_tags", None) if row is not None else None
    if not raw_spans:
        return []
    raw = row.text  # type: ignore[union-attr]
    written_length = len(raw.strip())
    lead = len(raw) - len(raw.lstrip())
    spans: list[tuple[int, int, str]] = []
    for span in raw_spans:
        try:
            key = tag_keys.get(UUID(str(span["tag_id"])))
            offset, length = int(span["offset"]), int(span["length"])
        except (KeyError, TypeError, ValueError):
            continue
        if key is None or offset < 0 or length < 1 or offset + length > len(raw):
            continue
        start = max(offset - lead, 0)
        end = min(offset + length - lead, written_length)
        if end > start:
            spans.append((start, end - start, key))
    spans.sort()
    return [f"{key} {{offset:{start}; length:{length};}}" for start, length, key in spans]


def _line_custom(values: list[str], line: Line, tag_keys: Mapping[UUID, str]) -> str:
    chunks = [_custom(values)]
    key = _tag_key(line, tag_keys)
    if key is not None:
        chunks.append(_structure_custom(key))
    chunks.extend(_span_chunks(line, tag_keys))
    return " ".join(chunks)


async def _load_tag_keys(
    session: AsyncSession, blocks: list[Block], lines: list[Line]
) -> dict[UUID, str]:
    """``{tag_id: key}`` for every tag this page references, in one query."""
    ids: set[UUID] = set()
    for element in (*blocks, *lines):
        tag_id = getattr(element, "tag_id", None)
        if tag_id is not None:
            ids.add(tag_id)
    for line in lines:
        row = _ground_truth_row(line)
        for span in (getattr(row, "text_tags", None) or []) if row is not None else []:
            try:
                ids.add(UUID(str(span["tag_id"])))
            except (KeyError, TypeError, ValueError):
                continue
    if not ids:
        return {}
    result = await session.execute(
        select(ProjectTag.id, ProjectTag.key).where(ProjectTag.id.in_(ids))
    )
    return {tag_id: key for tag_id, key in result.all()}


def _blocks_for(grouped: list[tuple[str, list[Line]]], blocks: list[Block]) -> list[Block | None]:
    """The block behind each region, or ``None`` for one this export synthesised."""
    by_region = {f"region_{block.id}": block for block in blocks}
    return [by_region.get(region_id) for region_id, _ in grouped]


def _region_polygon(
    block: Block | None,
    geometries: list[LineExportGeometry],
    bounds: tuple[int, int] | None,
) -> list[list[int]]:
    """The boundary a ``TextRegion`` carries.

    The block's own box when there is one, because that is the shape somebody drew
    or the segmenter emitted. Otherwise the bounding box of the lines inside,
    which is the honest answer for a region this export invented to hold lines
    that belong to no block. A region with neither falls back to the page.
    """
    box = quantize_polygon(geometry_points(getattr(block, "box", None)), bounds=bounds)
    if len(box) >= 3:
        return box
    corners = [point for geometry in geometries for point in geometry.coords]
    if corners:
        xs = [x for x, _ in corners]
        ys = [y for _, y in corners]
        return [
            [min(xs), min(ys)],
            [max(xs), min(ys)],
            [max(xs), max(ys)],
            [min(xs), max(ys)],
        ]
    width, height = bounds if bounds is not None else (1, 1)
    return [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]


def _group_lines_by_region(
    part: DocumentPart, blocks: list[Block], lines: list[Line]
) -> list[tuple[str, list[Line]]]:
    """The ``TextRegion``\\ s to write, each with its lines in reading order.

    One region per block, because a page with two columns held in two blocks is a
    page whose columns a trainer can see. The exception is the single-block page:
    the BLLA adapter emits exactly one block covering the whole page
    (``blla_runtime.build_blla_segment_response``), so splitting there would invent
    a structure nobody drew. One block, or none, means one region.

    Lines attached to no block go into a trailing region of their own rather than
    being folded into the first one: a line without a block is a line whose place
    on the page nobody has decided, and saying so is more useful than guessing.
    """
    ordered_blocks = sorted(blocks, key=lambda block: (block.order, str(block.id)))
    if len(ordered_blocks) <= 1:
        return [(f"region_{part.id}", list(lines))]

    by_block: dict[UUID, list[Line]] = {block.id: [] for block in ordered_blocks}
    orphans: list[Line] = []
    for line in lines:
        bucket = by_block.get(line.block_id) if line.block_id is not None else None
        (bucket if bucket is not None else orphans).append(line)

    grouped = [
        (f"region_{block.id}", by_block[block.id]) for block in ordered_blocks if by_block[block.id]
    ]
    if orphans:
        grouped.append((f"region_{part.id}_unassigned", orphans))
    return grouped or [(f"region_{part.id}", [])]


def _append_reading_order(page: Element, region_ids: list[str]) -> None:
    reading_order = SubElement(page, _page_tag("ReadingOrder"))
    group = SubElement(reading_order, _page_tag("OrderedGroup"), {"id": "reading_order"})
    for index, region_id in enumerate(region_ids):
        SubElement(
            group,
            _page_tag("RegionRefIndexed"),
            {"index": str(index), "regionRef": region_id},
        )


def _ground_truth_text(line: Line) -> str:
    """The approved text with its edge whitespace removed.

    A trainer reads this back as the label for the crop and learns it verbatim,
    edge spaces included: the Greek model emits a trailing space on lines whose
    June export carried one. Nothing in a manuscript line begins or ends with a
    space, so the export is where it stops (ADR 0007).
    """
    for transcription in line.transcriptions:
        if transcription.transcription.kind == TranscriptionKind.ground_truth:
            return transcription.text.strip()
    return ""
