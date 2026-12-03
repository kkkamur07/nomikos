"""A project's tagging vocabulary, and the rules that keep inline spans on their text.

ADR 0015. Three things live here:

* the pure rules: :func:`canonical_tag_key` (two spellings, one tag), the default
  vocabulary, :func:`page_region_type` (our key to a PAGE ``TextRegion`` type),
  :func:`shift_text_tags` (spans follow an edit of their text) and
  :func:`validate_text_tags` (what a client may store);
* :class:`ProjectTagService`, the vocabulary CRUD and the region and line tag writes.

Offsets and lengths of spans are in Unicode code points of the ground-truth text:
Python ``len(str)``, JavaScript ``Array.from(str).length``, never UTF-16 units.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from enum import StrEnum
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.exceptions import ConflictError, NotFoundError, ValidationError
from backend.document.application.document_access import DocumentAccess
from backend.document.infrastructure.document_repository import DocumentRepository
from backend.document.infrastructure.orm_models import (
    Block,
    Document,
    DocumentPart,
    Line,
    LineTranscription,
)
from backend.project.infrastructure.orm_models import ProjectTag
from backend.users.infrastructure.orm_models import User


class TagKind(StrEnum):
    """Where a tag applies: a region or line (``structure``) or characters (``text``)."""

    structure = "structure"
    text = "text"


MAX_TAG_NAME_LENGTH = 64
RESERVED_TAG_KEYS = frozenset({"nomikos", "structure", "readingorder", "split"})
# They would break the PAGE ``custom`` attribute grammar (``key {offset:N; length:M;}``).
_FORBIDDEN_KEY_CHARACTERS = frozenset("{};:")
_SEPARATOR_RUN = re.compile(r"[\s_-]+")


class InvalidTagNameError(ValidationError):
    """A tag name that has no usable canonical key (422)."""


class TagInUseError(ConflictError):
    """A delete without ``cascade`` of a tag still in use (409).

    ``usage_count`` is the number of regions, lines and spans that carry the tag, so
    the editor can say what a cascade would clear before the person confirms it.
    """

    def __init__(self, usage_count: int) -> None:
        super().__init__("This tag is in use; delete it with cascade to clear it")
        self.usage_count = usage_count


def tag_display_name(name: str) -> str:
    """The spelling shown for a tag: NFC, trimmed, internal whitespace collapsed.

    Raises :class:`InvalidTagNameError` when that is longer than 64 characters.
    """
    display = " ".join(unicodedata.normalize("NFC", name).split())
    if len(display) > MAX_TAG_NAME_LENGTH:
        raise InvalidTagNameError(f"Tag name must be at most {MAX_TAG_NAME_LENGTH} characters")
    return display


def canonical_tag_key(name: str) -> str:
    """The key two spellings of one tag share.

    NFC normalize, trim, collapse whitespace, casefold, turn every run of spaces,
    underscores and hyphens into one hyphen, strip hyphens at either end. "Page Number",
    "page_number " and "page-number" all give ``page-number``. Raises
    :class:`InvalidTagNameError` for an empty result, one over 64 characters, one holding
    ``{ } ; :``, and the reserved keys (``nomikos``, ``structure``, ``readingorder``,
    ``split``).
    """
    folded = unicodedata.normalize("NFC", tag_display_name(name).casefold())
    key = _SEPARATOR_RUN.sub("-", folded).strip("-")
    if not key:
        raise InvalidTagNameError("Tag name must contain a letter or a digit")
    if len(key) > MAX_TAG_NAME_LENGTH:
        raise InvalidTagNameError(f"Tag name must be at most {MAX_TAG_NAME_LENGTH} characters")
    if _FORBIDDEN_KEY_CHARACTERS & set(key):
        raise InvalidTagNameError("Tag name must not contain { } ; or :")
    if key in RESERVED_TAG_KEYS:
        raise InvalidTagNameError(f"'{key}' is reserved and cannot be a tag name")
    return key


# (key, display name, colour). Muted, low-saturation colours that stay apart from each
# other within a kind; a tag created by hand starts without a colour.
DEFAULT_TAGS: dict[TagKind, tuple[tuple[str, str, str], ...]] = {
    TagKind.structure: (
        ("paragraph", "Paragraph", "#6b7f99"),
        ("heading", "Heading", "#8a6d3b"),
        ("marginalia", "Marginalia", "#5f8a6e"),
        ("catchword", "Catchword", "#9a6a8a"),
        ("page-number", "Page number", "#7a7a7a"),
        ("header", "Header", "#5b8a8f"),
        ("footer", "Footer", "#8f805b"),
        ("drop-capital", "Drop capital", "#a0605a"),
        ("illustration", "Illustration", "#7d6a9a"),
        ("signature", "Signature", "#6a8a4f"),
        ("gloss", "Gloss", "#4f6d7a"),
    ),
    TagKind.text: (
        ("abbreviation", "Abbreviation", "#8a6d3b"),
        ("person", "Person", "#a0605a"),
        ("place", "Place", "#5f8a6e"),
        ("date", "Date", "#6b7f99"),
        ("unclear", "Unclear", "#7a7a7a"),
        ("gap", "Gap", "#4f6d7a"),
        ("supplied", "Supplied", "#7d6a9a"),
        ("rubric", "Rubric", "#a65a5a"),
        ("nomen-sacrum", "Nomen sacrum", "#9a6a8a"),
    ),
}

_PAGE_REGION_TYPES: dict[str, str] = {
    **{
        key: key
        for key in (
            "paragraph",
            "heading",
            "caption",
            "header",
            "footer",
            "page-number",
            "drop-capital",
            "credit",
            "floating",
            "marginalia",
            "footnote",
            "footnote-continued",
            "endnote",
            "list-label",
            "other",
        )
    },
    "catchword": "catch-word",
    "catch-word": "catch-word",
    "signature": "signature-mark",
    "signature-mark": "signature-mark",
    "toc-entry": "TOC-entry",
}


def page_region_type(key: str) -> str | None:
    """The PAGE ``TextRegion`` ``type`` for a structure tag key, or None when it has none."""
    return _PAGE_REGION_TYPES.get(key)


# --- Inline spans ---


def _span(tag_id: object, offset: int, length: int) -> dict:
    return {"tag_id": str(tag_id), "offset": offset, "length": length}


def _normalized(spans: Iterable[dict]) -> list[dict]:
    """Sorted by offset, length, tag id, with exact duplicates removed."""
    unique = {(span["offset"], span["length"], span["tag_id"]) for span in spans}
    return [_span(tag_id, offset, length) for offset, length, tag_id in sorted(unique)]


def shift_text_tags(old_text: str, new_text: str, spans: Iterable[Mapping]) -> list[dict]:
    """Move spans stored against ``old_text`` onto ``new_text``.

    The edit is found as the longest common prefix and then the longest common suffix
    (not overlapping the prefix), in code points: ``old_text[p:old_end]`` was replaced
    by ``new_text[p:new_end]`` (``inserted`` code points). Each span ``[a, b)`` then
    follows these rules, in order:

    1. ends at or before the edit (``b <= p``): unchanged, so text typed exactly at a
       span's end does NOT join it;
    2. starts at or after the removed text (``a >= old_end``): moved by the length
       change, so text typed exactly at a span's start does NOT join it either;
    3. otherwise the span overlaps the edit and keeps only its surviving characters,
       ``[a, p)`` on the left and ``[old_end, b)`` on the right:

       * both sides survive (``a < p`` and ``old_end < b``): the inserted text joins it,
         length ``(p - a) + inserted + (b - old_end)``. Typing strictly inside a span is
         this case;
       * only the left side: it keeps its start, length ``p - a``;
       * only the right side: it starts after the inserted text, at ``new_end``,
         length ``b - old_end``;
       * neither (the edit covers the whole span, as replacing it does): dropped.

    The result is sorted by offset, length and tag id, with exact duplicates removed.
    The editor mirrors this function, so any change here must be made there too.
    """
    old_length, new_length = len(old_text), len(new_text)
    prefix = 0
    limit = min(old_length, new_length)
    while prefix < limit and old_text[prefix] == new_text[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < limit - prefix
        and old_text[old_length - 1 - suffix] == new_text[new_length - 1 - suffix]
    ):
        suffix += 1
    old_end = old_length - suffix
    new_end = new_length - suffix
    delta = new_length - old_length
    inserted = new_end - prefix

    shifted: list[dict] = []
    for span in spans:
        start = int(span["offset"])
        end = start + int(span["length"])
        tag_id = span["tag_id"]
        if end <= prefix:
            shifted.append(_span(tag_id, start, end - start))
            continue
        if start >= old_end:
            shifted.append(_span(tag_id, start + delta, end - start))
            continue
        left = max(0, prefix - start)
        right = max(0, end - old_end)
        if left and right:
            shifted.append(_span(tag_id, start, left + inserted + right))
        elif left:
            shifted.append(_span(tag_id, start, left))
        elif right:
            shifted.append(_span(tag_id, new_end, right))
    return _normalized(shifted)


def _clipped(tag_id: object, start: int, end: int, shift: int, limit: int) -> dict | None:
    """``[start, end)`` moved by ``-shift`` and cut to ``[0, limit)``, or None if empty."""
    start, end = max(start - shift, 0), min(end - shift, limit)
    return _span(tag_id, start, end - start) if end > start else None


def split_text_tags(
    text: str, offset: int, spans: Iterable[Mapping]
) -> tuple[list[dict], list[dict]]:
    """Partition spans on ``text`` between the two pieces of a cut at ``offset``.

    The pieces are ``text[:offset].rstrip()`` and ``text[offset:].lstrip()``, the
    halves a caret split writes (ADR 0014). A span wholly on one side stays with that
    piece (moved to the second piece's start when it is on the right); a span across
    the cut becomes two, one per piece. Characters lost to the trim are dropped from
    the spans, and a span left with none is gone. Offsets are code points.
    """
    first_length = len(text[:offset].rstrip())
    right = text[offset:]
    second_start = offset + len(right) - len(right.lstrip())
    second_length = len(right.lstrip())
    first: list[dict] = []
    second: list[dict] = []
    for span in spans:
        start = int(span["offset"])
        end = start + int(span["length"])
        if (piece := _clipped(span["tag_id"], start, end, 0, first_length)) is not None:
            first.append(piece)
        if (piece := _clipped(span["tag_id"], start, end, second_start, second_length)) is not None:
            second.append(piece)
    return _normalized(first), _normalized(second)


def join_text_tags(pieces: Iterable[tuple[str, Iterable[Mapping]]]) -> list[dict]:
    """Spans of texts joined as ``" ".join(text.strip() for text in texts)``.

    Each piece's spans move by that piece's start in the joined text (the single
    spaces included) less the whitespace its strip removed; characters lost to the
    strip are dropped from the spans. Offsets are code points.
    """
    joined: list[dict] = []
    position = 0
    for text, spans in pieces:
        stripped = text.strip()
        lead = len(text) - len(text.lstrip())
        for span in spans:
            start = int(span["offset"])
            end = start + int(span["length"])
            piece = _clipped(span["tag_id"], start, end, lead, len(stripped))
            if piece is not None:
                piece["offset"] += position
                joined.append(piece)
        position += len(stripped) + 1
    return _normalized(joined)


def validate_text_tags(
    text: str, spans: Iterable[Mapping], allowed_tag_ids: Iterable[UUID | str]
) -> list[dict]:
    """The spans a client sent, checked against ``text`` and normalized.

    Raises :class:`ValidationError` (422) naming the first bad span: a negative offset,
    a length under 1, an end past ``len(text)`` (code points), or a tag that is not in
    ``allowed_tag_ids``. Nothing is dropped silently. Returns the spans sorted by offset,
    length and tag id with exact duplicates removed.
    """
    allowed = {str(tag_id) for tag_id in allowed_tag_ids}
    text_length = len(text)
    checked: list[dict] = []
    for index, span in enumerate(spans):
        tag_id, offset, length = str(span["tag_id"]), span["offset"], span["length"]
        label = f"text_tags[{index}]"
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValidationError(f"{label}: offset must be a whole number of at least 0")
        if not isinstance(length, int) or isinstance(length, bool) or length < 1:
            raise ValidationError(f"{label}: length must be a whole number of at least 1")
        if offset + length > text_length:
            raise ValidationError(
                f"{label}: offset {offset} + length {length} runs past the end of the text "
                f"({text_length} characters)"
            )
        if tag_id not in allowed:
            raise ValidationError(f"{label}: tag {tag_id} is not a text tag of this project")
        checked.append(_span(tag_id, offset, length))
    return _normalized(checked)


async def project_text_tag_ids(session: AsyncSession, project_id: UUID) -> set[UUID]:
    """The ids of the project's ``text`` tags: the only tags a span may name."""
    return set(
        await session.scalars(
            select(ProjectTag.id).where(
                ProjectTag.project_id == project_id, ProjectTag.kind == TagKind.text.value
            )
        )
    )


# --- The service ---


class ProjectTagService:
    """The vocabulary CRUD, and setting a region's or a line's structural tag.

    Every entry point authorizes through :class:`DocumentAccess`, the same checks the
    layout routes use: a member of the project, 403 for a signed-in non-member.
    """

    def __init__(
        self,
        documents: DocumentRepository | None = None,
        access: DocumentAccess | None = None,
    ) -> None:
        self._documents = documents or DocumentRepository()
        self._access = access or DocumentAccess(documents=self._documents)

    async def list_tags(
        self, session: AsyncSession, user: User, project_id: UUID
    ) -> list[ProjectTag]:
        await self._access.require_project(session, user, project_id)
        if await self._seed_defaults(session, project_id):
            await session.commit()
        result = await session.scalars(
            select(ProjectTag)
            .where(ProjectTag.project_id == project_id)
            .order_by(ProjectTag.kind, ProjectTag.created_at, ProjectTag.key)
        )
        return list(result.all())

    async def create_tag(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        *,
        kind: TagKind,
        name: str,
        color: str | None = None,
    ) -> tuple[ProjectTag, bool]:
        """The tag, and whether it was created (False: the name matched an existing one)."""
        key = canonical_tag_key(name)
        await self._access.require_project(session, user, project_id)
        # Seed first, so a project whose first tag action is a create still gets the
        # defaults of that kind instead of losing them for good.
        await self._seed_defaults(session, project_id)
        inserted = await session.scalar(
            insert(ProjectTag)
            .values(
                project_id=project_id,
                kind=kind.value,
                key=key,
                name=tag_display_name(name),
                color=color,
            )
            .on_conflict_do_nothing(index_elements=["project_id", "kind", "key"])
            .returning(ProjectTag.id)
        )
        await session.commit()
        tag = await session.scalar(
            select(ProjectTag).where(
                ProjectTag.project_id == project_id,
                ProjectTag.kind == kind.value,
                ProjectTag.key == key,
            )
        )
        if tag is None:  # pragma: no cover - deleted between the insert and this read
            raise NotFoundError("Tag not found")
        return tag, inserted is not None

    async def update_tag(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        tag_id: UUID,
        **updates: object,
    ) -> ProjectTag:
        """Rename (which re-derives the key) and recolour. Only the keys sent are applied."""
        await self._access.require_project(session, user, project_id)
        tag = await self._tag_or_404(session, project_id, tag_id)
        if "name" in updates:
            name = str(updates["name"])
            key = canonical_tag_key(name)
            clash = await session.scalar(
                select(ProjectTag.id).where(
                    ProjectTag.project_id == project_id,
                    ProjectTag.kind == tag.kind,
                    ProjectTag.key == key,
                    ProjectTag.id != tag.id,
                )
            )
            if clash is not None:
                raise ConflictError("Another tag of this kind already has that name")
            tag.key = key
            tag.name = tag_display_name(name)
        if "color" in updates:
            tag.color = updates["color"]  # type: ignore[assignment]
        try:
            await session.commit()
        except IntegrityError as error:
            # A concurrent rename or create took the key between the check and the write.
            await session.rollback()
            raise ConflictError("Another tag of this kind already has that name") from error
        await session.refresh(tag)
        return tag

    async def delete_tag(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        tag_id: UUID,
        *,
        cascade: bool = False,
    ) -> None:
        """Delete a tag; 409 while a region, line or span uses it unless ``cascade``.

        With ``cascade`` the spans naming it are removed from every ground-truth row of
        the project, and the foreign keys clear it from regions and lines.
        """
        await self._access.require_project(session, user, project_id)
        tag = await self._tag_or_404(session, project_id, tag_id)
        rows = await self._rows_with_span(session, project_id, tag.id)
        if not cascade:
            usage = sum(
                1 for row in rows for span in row.text_tags or [] if span["tag_id"] == str(tag.id)
            ) + await self._structure_usage(session, project_id, tag.id)
            if usage:
                raise TagInUseError(usage)
        else:
            # The spans are part of the text a line carries, so hold the parts while
            # rewriting them, like every other ground-truth writer, then re-read.
            part_ids = set(
                await session.scalars(
                    select(Line.part_id).where(Line.id.in_([row.line_id for row in rows]))
                )
            )
            await self._documents.lock_parts(session, part_ids)
            for row in await self._rows_with_span(session, project_id, tag.id):
                kept = [span for span in row.text_tags or [] if span["tag_id"] != str(tag.id)]
                row.text_tags = kept or None
        await session.delete(tag)
        await session.commit()

    async def set_block_tag(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        block_id: UUID,
        tag_id: UUID | None,
    ) -> Block:
        context = await self._access.require_part(session, user, project_id, document_id, part_id)
        await self._documents.lock_part(session, part_id)
        block = await self._documents.get_block_in_part(session, context.part.id, block_id)
        if block is None:
            raise NotFoundError("Block not found")
        await self._require_structure_tag(session, project_id, tag_id)
        block.tag_id = tag_id
        await session.commit()
        await session.refresh(block)
        return block

    async def set_line_tag(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        line_id: UUID,
        tag_id: UUID | None,
    ) -> Line:
        context = await self._access.require_part(session, user, project_id, document_id, part_id)
        await self._documents.lock_part(session, part_id)
        line = await self._documents.get_line_in_part(session, context.part.id, line_id)
        if line is None:
            raise NotFoundError("Line not found")
        await self._require_structure_tag(session, project_id, tag_id)
        # Geometry, source and order are untouched: a tag says what the line is, not
        # who drew it. ``updated_at`` moves with the UPDATE like any line write.
        line.tag_id = tag_id
        line.updated_by = user.id
        await session.commit()
        refreshed = await self._documents.get_line_in_part(session, context.part.id, line_id)
        if refreshed is None:  # pragma: no cover - the part is locked until the commit
            raise NotFoundError("Line not found")
        return refreshed

    # --- Helpers ---

    async def _seed_defaults(self, session: AsyncSession, project_id: UUID) -> bool:
        """Insert the default vocabulary of every kind the project has no tag of.

        ``ON CONFLICT DO NOTHING`` on the unique key makes two concurrent first calls
        safe: both insert, the second inserts nothing. Returns whether it tried.
        """
        present = set(
            await session.scalars(
                select(ProjectTag.kind).where(ProjectTag.project_id == project_id).distinct()
            )
        )
        rows = [
            {"project_id": project_id, "kind": kind.value, "key": key, "name": name, "color": color}
            for kind, defaults in DEFAULT_TAGS.items()
            if kind.value not in present
            for key, name, color in defaults
        ]
        if not rows:
            return False
        await session.execute(
            insert(ProjectTag)
            .values(rows)
            .on_conflict_do_nothing(index_elements=["project_id", "kind", "key"])
        )
        return True

    async def _tag_or_404(
        self, session: AsyncSession, project_id: UUID, tag_id: UUID
    ) -> ProjectTag:
        tag = await session.get(ProjectTag, tag_id)
        if tag is None or tag.project_id != project_id:
            raise NotFoundError("Tag not found")
        return tag

    async def _require_structure_tag(
        self, session: AsyncSession, project_id: UUID, tag_id: UUID | None
    ) -> None:
        if tag_id is None:
            return
        tag = await session.get(ProjectTag, tag_id)
        if tag is None or tag.project_id != project_id or tag.kind != TagKind.structure.value:
            raise ValidationError("tag_id must be a structure tag of this project")

    async def _structure_usage(self, session: AsyncSession, project_id: UUID, tag_id: UUID) -> int:
        """How many regions and lines of the project carry the tag."""
        total = 0
        for model in (Block, Line):
            total += (
                await session.scalar(
                    select(func.count(model.id))
                    .join(DocumentPart, model.part_id == DocumentPart.id)
                    .join(Document, DocumentPart.document_id == Document.id)
                    .where(Document.project_id == project_id, model.tag_id == tag_id)
                )
                or 0
            )
        return total

    async def _rows_with_span(
        self, session: AsyncSession, project_id: UUID, tag_id: UUID
    ) -> list[LineTranscription]:
        result = await session.scalars(
            select(LineTranscription)
            .join(Line, LineTranscription.line_id == Line.id)
            .join(DocumentPart, Line.part_id == DocumentPart.id)
            .join(Document, DocumentPart.document_id == Document.id)
            .where(
                Document.project_id == project_id,
                LineTranscription.text_tags.contains([{"tag_id": str(tag_id)}]),
            )
        )
        return list(result.all())
