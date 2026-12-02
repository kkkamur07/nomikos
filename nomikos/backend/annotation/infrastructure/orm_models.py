from __future__ import annotations

import uuid
from datetime import datetime
from typing import NotRequired

from sqlalchemy import DateTime, ForeignKey, Index, Integer, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column
from typing_extensions import TypedDict

from infrastructure.db import Base


class SnapshotModelRow(TypedDict):
    """One model-layer transcription of a line, as a snapshot keeps it."""

    transcription_id: str
    text: str
    confidence: float | None
    character_confidences: list[float] | None


class SnapshotLineState(TypedDict):
    """One line as stored in a history snapshot's ``lines`` list."""

    id: str
    block_id: str | None
    order: int
    kind: str
    points: object
    baseline: NotRequired[object]
    mask: NotRequired[object]
    source: str
    source_metadata: object
    kraken_ceiling: object
    approved_text: str | None
    # The model origin (ADR 0013). Absent from snapshots taken before runs were
    # recorded, like the geometry keys above.
    segmentation_run_id: NotRequired[str | None]
    run_external_id: NotRequired[str | None]
    # The line's structural tag and its ground-truth inline tags (ADR 0015). Written
    # only when set, and absent from snapshots taken before tags existed.
    tag_id: NotRequired[str | None]
    text_tags: NotRequired[list[dict] | None]
    # Model-layer rows and the page-text lines paired here (ADR 0014). Absent from
    # older snapshots, which then restore ground truth only, as before.
    model_rows: NotRequired[list[SnapshotModelRow]]
    paired_text_line_ids: NotRequired[list[str]]


class SnapshotState(TypedDict):
    """The restorable page state stored on a history snapshot row."""

    lines: list[SnapshotLineState]
    # "undo" for the editor's undo points; absent on manual snapshots.
    purpose: NotRequired[str]


class AnnotationHistorySnapshot(Base):
    """Compact restorable Page annotation state."""

    __tablename__ = "annotation_history_snapshots"
    __table_args__ = (
        Index(
            "ix_annotation_history_snapshots_part_created",
            "part_id",
            "created_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    part_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("document_parts.id", ondelete="CASCADE"), index=True
    )
    state: Mapped[SnapshotState] = mapped_column(JSONB)
    line_count: Mapped[int] = mapped_column(Integer, default=0)
    paired_line_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
