"""Tests for persisting an explicit reading order for a document part's lines."""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError as PydanticValidationError

from backend.core.exceptions import ValidationError
from backend.document.api.documents.layout import router as layout_router
from backend.document.api.schemas import ReorderLinesRequest
from backend.document.application.document_access import PartContext
from backend.document.application.layout_service import LayoutService
from backend.document.infrastructure.orm_models import (
    Block,
    Document,
    DocumentPart,
    Line,
    LineGeometryKind,
    LineSource,
)
from backend.users.infrastructure.orm_models import User

_POINTS = [[10.0, 10.0], [40.0, 10.0], [40.0, 25.0], [10.0, 25.0]]


def _user() -> User:
    return User(id=uuid.uuid4(), email="editor@example.test")


def _line(
    part_id: uuid.UUID,
    order: int,
    *,
    block_id: uuid.UUID | None = None,
    source: LineSource = LineSource.kraken,
) -> Line:
    return Line(
        id=uuid.uuid4(),
        part_id=part_id,
        block_id=block_id,
        order=order,
        kind=LineGeometryKind.polygon,
        points=_POINTS,
        baseline={"points": [[10.0, 20.0], [40.0, 20.0]]},
        mask={"points": _POINTS},
        source=source,
        manual_geometry=(source == LineSource.manual),
    )


class _Session:
    def __init__(self) -> None:
        self.commits = 0

    async def commit(self) -> None:
        self.commits += 1


class _Repository:
    def __init__(
        self,
        part: DocumentPart,
        lines: list[Line],
        blocks: list[Block] | None = None,
    ) -> None:
        self._part = part
        self.lines = list(lines)
        self.blocks = list(blocks or [])
        self.locks = 0

    async def lock_part(self, _session, _part_id) -> None:
        self.locks += 1

    async def list_part_lines(self, _session, _part_id) -> list[Line]:
        return sorted(self.lines, key=lambda line: line.order)

    async def list_part_blocks(self, _session, _part_id) -> list[Block]:
        return sorted(self.blocks, key=lambda block: block.order)


class _StubAccess:
    def __init__(self, document: Document, part: DocumentPart) -> None:
        self._document = document
        self._part = part

    async def require_part(self, *_args, **_kwargs) -> PartContext:
        return PartContext(project=object(), document=self._document, part=self._part)


def _setup(
    lines: list[Line],
    blocks: list[Block] | None = None,
) -> tuple[LayoutService, _Session, Document, DocumentPart, _Repository]:
    document = Document(id=uuid.uuid4(), project_id=uuid.uuid4(), name="codex")
    part = DocumentPart(
        id=lines[0].part_id if lines else uuid.uuid4(),
        document_id=document.id,
        order=0,
        image_key="page.webp",
    )
    repo = _Repository(part, lines, blocks)
    service = LayoutService(documents=repo, access=_StubAccess(document, part))
    return service, _Session(), document, part, repo


@pytest.mark.asyncio
async def test_reorder_part_lines_persists_dense_order_without_touching_geometry():
    part_id = uuid.uuid4()
    a = _line(part_id, 0, source=LineSource.kraken)
    b = _line(part_id, 1, source=LineSource.kraken)
    c = _line(part_id, 2, source=LineSource.manual)
    service, session, doc, part, repo = _setup([a, b, c])
    user = _user()

    result = await service.reorder_part_lines(
        session,
        user,
        doc.project_id,
        doc.id,
        part.id,
        line_ids=[c.id, a.id, b.id],
    )

    assert [line.id for line in result] == [c.id, a.id, b.id]
    assert [line.order for line in result] == [0, 1, 2]
    assert repo.locks == 1
    assert session.commits == 1
    # Reordering does not claim human authorship over model-drawn geometry.
    assert a.source == LineSource.kraken
    assert a.manual_geometry is False
    assert b.source == LineSource.kraken
    assert b.manual_geometry is False
    assert c.source == LineSource.manual
    assert a.updated_by == user.id
    assert b.updated_by == user.id
    assert c.updated_by == user.id


@pytest.mark.asyncio
async def test_reorder_part_lines_preserves_region_grouping_and_in_region_order():
    part_id = uuid.uuid4()
    block_1 = Block(
        id=uuid.uuid4(), part_id=part_id, order=0, box={"points": _POINTS}, manual_geometry=True
    )
    block_2 = Block(
        id=uuid.uuid4(), part_id=part_id, order=1, box={"points": _POINTS}, manual_geometry=True
    )
    a = _line(part_id, 0, block_id=block_1.id)
    b = _line(part_id, 1, block_id=block_1.id)
    c = _line(part_id, 2, block_id=block_2.id)
    d = _line(part_id, 3, block_id=block_2.id)
    service, session, doc, part, _ = _setup([a, b, c, d], blocks=[block_1, block_2])

    result = await service.reorder_part_lines(
        session,
        _user(),
        doc.project_id,
        doc.id,
        part.id,
        line_ids=[b.id, a.id, d.id, c.id],
    )

    assert [line.id for line in result] == [b.id, a.id, d.id, c.id]
    assert [line.order for line in result] == [0, 1, 2, 3]


@pytest.mark.asyncio
async def test_reorder_part_lines_rejects_missing_unknown_or_duplicate_ids():
    part_id = uuid.uuid4()
    a = _line(part_id, 0)
    b = _line(part_id, 1)
    service, session, doc, part, _ = _setup([a, b])
    user = _user()

    with pytest.raises(ValidationError):
        await service.reorder_part_lines(
            session, user, doc.project_id, doc.id, part.id, line_ids=[a.id]
        )

    with pytest.raises(ValidationError):
        await service.reorder_part_lines(
            session, user, doc.project_id, doc.id, part.id, line_ids=[a.id, uuid.uuid4()]
        )

    with pytest.raises(ValidationError):
        await service.reorder_part_lines(
            session, user, doc.project_id, doc.id, part.id, line_ids=[a.id, a.id]
        )

    assert session.commits == 0


def test_reorder_lines_request_schema_validates_distinct_non_empty_ids():
    uid = uuid.uuid4()
    req = ReorderLinesRequest(line_ids=[uid])
    assert req.line_ids == [uid]

    with pytest.raises(PydanticValidationError):
        ReorderLinesRequest(line_ids=[])

    with pytest.raises(PydanticValidationError):
        ReorderLinesRequest(line_ids=[uid, uid])


def test_reorder_route_is_registered_before_line_id_patch_route():
    patch_paths = [
        route.path for route in layout_router.routes if "PATCH" in getattr(route, "methods", set())
    ]
    reorder_path = "/projects/{project_id}/documents/{document_id}/parts/{part_id}/lines/reorder"
    single_path = "/projects/{project_id}/documents/{document_id}/parts/{part_id}/lines/{line_id}"
    assert reorder_path in patch_paths
    assert single_path in patch_paths
    assert patch_paths.index(reorder_path) < patch_paths.index(single_path)
