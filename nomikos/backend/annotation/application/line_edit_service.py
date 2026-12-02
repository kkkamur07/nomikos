"""The editor's manual split and bulk delete (ADR 0014).

Same shape as :mod:`line_merge_service`: access check, then the part lock, then
read, change, renumber the whole part and answer with its whole line list, so
the client replaces its state instead of reconciling orders it cannot compute.

A split keeps the original row as the first piece in reading order, so its id,
pairing and every transcription stay where they were; a new row is created for
the second piece right after it. Text moves only when the cut was placed in the
text (a caret offset); a cut drawn on the canvas leaves all text on the first
piece, since nothing says where in the text it falls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from backend.annotation.application import line_shapes, line_text
from backend.annotation.application.line_geometry import geometry_points
from backend.core.exceptions import NotFoundError, ValidationError
from backend.document.application.document_access import DocumentAccess
from backend.document.application.ground_truth import GroundTruthText
from backend.document.application.reading_order import block_ranks, renumber
from backend.document.infrastructure.document_repository import DocumentRepository
from backend.document.infrastructure.orm_models import Line, LineGeometryKind
from backend.project.application.tags import shift_text_tags, split_text_tags
from backend.users.infrastructure.orm_models import User

#: One request may clear a page of noise, not a document.
MAX_BULK_DELETE_LINES = 500


@dataclass(frozen=True)
class TextOffsetCut:
    """A caret placed in the line's text: cut where that share of the line falls."""

    offset: int
    text: str | None = None
    kind: Literal["text_offset"] = "text_offset"


@dataclass(frozen=True)
class LineCut:
    """A straight stroke drawn across the segment, in page coordinates."""

    start: list[float]
    end: list[float]
    kind: Literal["line"] = "line"


Cut = TextOffsetCut | LineCut


class LineEditService:
    def __init__(
        self,
        documents: DocumentRepository | None = None,
        access: DocumentAccess | None = None,
        ground_truth: GroundTruthText | None = None,
    ) -> None:
        self._documents = documents or DocumentRepository()
        self._access = access or DocumentAccess(documents=self._documents)
        self._ground_truth = ground_truth or GroundTruthText(documents=self._documents)

    async def split_line(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        line_id: UUID,
        cut: Cut,
    ) -> list[Line]:
        """Cut one line in two, and answer with the part's whole list."""
        context = await self._access.require_part(session, user, project_id, document_id, part_id)
        await self._documents.lock_part(session, part_id)
        lines = await self._documents.list_part_lines(session, part_id)
        line = next((candidate for candidate in lines if candidate.id == line_id), None)
        if line is None:
            raise NotFoundError("Line not found")
        points = [list(point) for point in (line.points or [])]
        baseline = geometry_points(line.baseline)

        texts: tuple[str, str] | None = None
        spans: tuple[list[dict], list[dict]] = ([], [])
        if isinstance(cut, TextOffsetCut):
            base, writes_truth = self._base_text(line, cut.text)
            if not 1 <= cut.offset <= len(base) - 1:
                raise ValidationError("The offset must fall inside the line's text")
            rtl = line_shapes.reads_rtl(base)
            x = line_shapes.offset_cut_x(points, baseline, cut.offset / len(base), rtl=rtl)
            first, second = line_shapes.split_at_x(points, x, rtl=rtl)
            if writes_truth:
                texts = (base[: cut.offset].rstrip(), base[cut.offset :].lstrip())
                spans = split_text_tags(base, cut.offset, self._spans_on(line, base))
        else:
            direction = line_text.ground_truth_text(line) or line_text.first_model_text(line)
            rtl = line_shapes.reads_rtl(direction) if direction else False
            first, second = line_shapes.split_by_line(points, cut.start, cut.end, rtl=rtl)

        line.points = first
        # A rectangle cut along a stroke is no longer one.
        line.kind = LineGeometryKind.polygon
        line.mask = {"points": first}
        line.baseline = {"points": line_shapes.piece_baseline(baseline, first)}
        line.manual_geometry = True
        line.updated_by = user.id
        fresh = Line(
            # Set here, not at flush: renumbering keys on it before the insert.
            id=uuid4(),
            part_id=part_id,
            block_id=line.block_id,
            baseline={"points": line_shapes.piece_baseline(baseline, second)},
            mask={"points": second},
            kind=LineGeometryKind.polygon,
            points=second,
            source=line.source,
            source_metadata=line.source_metadata,
            # Both pieces come from the same proposed line, so both keep its origin,
            # as ``SegmentHealthService.apply_split`` does.
            segmentation_run_id=line.segmentation_run_id,
            run_external_id=line.run_external_id,
            manual_geometry=True,
            order=line.order,
            updated_by=user.id,
            # The new piece is still part of the line the person typed (ADR 0015).
            tag_id=line.tag_id,
        )
        fresh.transcriptions = []
        session.add(fresh)

        if texts is not None:
            layer = await self._ground_truth.layer_for(session, context.document)
            await self._ground_truth.write(session, line, layer, texts[0] or None, spans[0])
            await self._ground_truth.write(session, fresh, layer, texts[1] or None, spans[1])

        sequence: list[Line] = []
        for candidate in lines:
            sequence.append(candidate)
            if candidate is line:
                sequence.append(fresh)
        await self._renumber(session, part_id, sequence)
        await session.commit()
        return await self._documents.list_part_lines(session, part_id)

    async def delete_lines(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        line_ids: list[UUID],
    ) -> list[Line]:
        """Delete several lines at once; all of them or, on any unknown id, none."""
        if not line_ids or len(line_ids) > MAX_BULK_DELETE_LINES:
            raise ValidationError(f"Name between 1 and {MAX_BULK_DELETE_LINES} lines")
        if len(set(line_ids)) != len(line_ids):
            raise ValidationError("Line ids must be distinct")
        # The checks ``LayoutService.delete_part_line`` makes, in its order.
        await self._access.require_part(session, user, project_id, document_id, part_id)
        await self._documents.lock_part(session, part_id)
        lines = await self._documents.list_part_lines(session, part_id)
        chosen = set(line_ids)
        if chosen - {line.id for line in lines}:
            raise NotFoundError("Line not found")
        for line in lines:
            if line.id in chosen:
                # Pairings pointing here are released by ``ON DELETE SET NULL``.
                await session.delete(line)
        await self._renumber(session, part_id, [line for line in lines if line.id not in chosen])
        await session.commit()
        return await self._documents.list_part_lines(session, part_id)

    # -- internals -------------------------------------------------------

    @staticmethod
    def _base_text(line: Line, given: str | None) -> tuple[str, bool]:
        """The text a caret offset counts in, and whether the halves become ground truth."""
        if given is not None:
            return given, True
        truth = line_text.ground_truth_text(line)
        if truth:
            return truth, True
        model = line_text.first_model_text(line)
        if model:
            return model, False
        raise ValidationError("This line has no text to place the cut in")

    @staticmethod
    def _spans_on(line: Line, base: str) -> list[dict]:
        """The line's stored inline tags, placed against ``base`` (ADR 0015).

        ``base`` is the stored ground truth, or the box's unsaved text, onto which
        the stored spans follow the edit the way a text save would move them.
        """
        row = line_text.ground_truth_row(line)
        if row is None or not row.text_tags:
            return []
        if row.text == base:
            return list(row.text_tags)
        return shift_text_tags(row.text, base, row.text_tags)

    async def _renumber(self, session: AsyncSession, part_id: UUID, sequence: list[Line]) -> None:
        """Contiguous orders over ``sequence``, region first, as the merge does."""
        blocks = sorted(
            await self._documents.list_part_blocks(session, part_id), key=lambda block: block.order
        )
        orders = renumber(sequence, block_ranks(blocks))  # type: ignore[type-var]
        for line in sequence:
            line.order = orders[line.id]


__all__ = [
    "MAX_BULK_DELETE_LINES",
    "Cut",
    "LineCut",
    "LineEditService",
    "TextOffsetCut",
]
