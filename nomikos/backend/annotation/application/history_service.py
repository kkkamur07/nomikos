from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from backend.annotation.infrastructure.orm_models import (
    AnnotationHistorySnapshot,
    SnapshotLineState,
)
from backend.core.exceptions import NotFoundError
from backend.document.application.document_service import DocumentService
from backend.document.infrastructure.document_repository import DocumentRepository
from backend.document.infrastructure.orm_models import (
    Line,
    LineGeometryKind,
    LineSource,
    LineTranscription,
    PageTranscriptionLine,
    Transcription,
    TranscriptionKind,
)
from backend.users.infrastructure.orm_models import User

HISTORY_RETENTION_LIMIT = 5

#: Who a snapshot is for. "manual" ones are the history panel's; "undo" ones are
#: the editor's way back from a merge, split or group delete (ADR 0014). Each
#: purpose keeps its own newest ``HISTORY_RETENTION_LIMIT``, so undo points never
#: push a manual snapshot out. Stored in the state JSON; no key means manual.
SNAPSHOT_PURPOSES = ("manual", "undo")


def _purpose_is(purpose: str):
    return func.coalesce(AnnotationHistorySnapshot.state["purpose"].astext, "manual") == purpose


class AnnotationHistoryService:
    def __init__(
        self,
        documents: DocumentRepository | None = None,
        document_service: DocumentService | None = None,
    ) -> None:
        self._documents = documents or DocumentRepository()
        self._document_service = document_service or DocumentService(documents=self._documents)

    async def create_snapshot(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        purpose: str = "manual",
    ) -> AnnotationHistorySnapshot:
        await self._require_part(session, user, project_id, document_id, part_id)
        await self._documents.lock_part(session, part_id)
        lines = await self._documents.list_part_lines(session, part_id)
        pairings = await self._pairings(session, part_id)
        state = {"lines": [self._line_state(line, pairings) for line in lines]}
        if purpose != "manual":
            state["purpose"] = purpose
        snapshot = AnnotationHistorySnapshot(
            part_id=part_id,
            state=state,
            line_count=len(lines),
            paired_line_count=sum(
                1
                for line in state["lines"]
                if isinstance(line["approved_text"], str) and line["approved_text"].strip()
            ),
        )
        session.add(snapshot)
        await session.flush()
        await self._prune_snapshots(session, part_id, purpose)
        await session.commit()
        await session.refresh(snapshot)
        return snapshot

    async def list_snapshots(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        purpose: str = "manual",
    ) -> list[AnnotationHistorySnapshot]:
        await self._require_part(session, user, project_id, document_id, part_id)
        result = await session.execute(
            select(AnnotationHistorySnapshot)
            .options(
                load_only(
                    AnnotationHistorySnapshot.id,
                    AnnotationHistorySnapshot.part_id,
                    AnnotationHistorySnapshot.line_count,
                    AnnotationHistorySnapshot.paired_line_count,
                    AnnotationHistorySnapshot.created_at,
                )
            )
            .where(AnnotationHistorySnapshot.part_id == part_id, _purpose_is(purpose))
            .order_by(
                AnnotationHistorySnapshot.created_at.desc(), AnnotationHistorySnapshot.id.desc()
            )
        )
        return list(result.scalars().all())

    async def restore_snapshot(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        snapshot_id: UUID,
    ) -> list[Line]:
        await self._require_part(session, user, project_id, document_id, part_id)
        snapshot = await self._snapshot_or_404(session, part_id, snapshot_id)
        lines = [
            {
                "id": UUID(line["id"]),
                "order": line["order"],
                "kind": LineGeometryKind(line["kind"]),
                "points": line["points"],
                "block_id": UUID(line["block_id"]) if line.get("block_id") is not None else None,
                "source": LineSource(line["source"]),
                "source_metadata": line["source_metadata"],
                "baseline": line.get("baseline"),
                "mask": line.get("mask"),
                "kraken_ceiling": line["kraken_ceiling"],
                "approved_text": line["approved_text"],
                # Absent from snapshots taken before runs were recorded; those lines
                # simply come back without an origin, as they were saved.
                "segmentation_run_id": (
                    UUID(line["segmentation_run_id"])
                    if line.get("segmentation_run_id") is not None
                    else None
                ),
                "run_external_id": line.get("run_external_id"),
            }
            for line in snapshot.state["lines"]
        ]
        restored = await self._document_service.replace_part_lines(
            session,
            user,
            project_id,
            document_id,
            part_id,
            lines=lines,
            allow_new_ids=True,
            restore_origin=True,
        )
        if not any(
            "model_rows" in line or "paired_text_line_ids" in line
            for line in snapshot.state["lines"]
        ):
            return restored
        return await self._restore_layers_and_pairings(
            session, document_id, part_id, snapshot.state["lines"]
        )

    async def _restore_layers_and_pairings(
        self,
        session: AsyncSession,
        document_id: UUID,
        part_id: UUID,
        states: list[SnapshotLineState],
    ) -> list[Line]:
        """Put back what ``replace_part_lines`` does not write: model text and pairings.

        A separate transaction after the line replace, under the same part lock. A
        model layer deleted since the snapshot is skipped rather than recreated.
        """
        await self._documents.lock_part(session, part_id)
        model_layers = set(
            (
                await session.execute(
                    select(Transcription.id).where(
                        Transcription.document_id == document_id,
                        Transcription.kind == TranscriptionKind.model,
                    )
                )
            )
            .scalars()
            .all()
        )
        with_rows = [state for state in states if "model_rows" in state]
        if with_rows and model_layers:
            await session.execute(
                delete(LineTranscription).where(
                    LineTranscription.line_id.in_([UUID(state["id"]) for state in with_rows]),
                    LineTranscription.transcription_id.in_(model_layers),
                )
            )
            for state in with_rows:
                for row in state["model_rows"]:
                    if UUID(row["transcription_id"]) not in model_layers:
                        continue
                    session.add(
                        LineTranscription(
                            line_id=UUID(state["id"]),
                            transcription_id=UUID(row["transcription_id"]),
                            text=row["text"],
                            confidence=row["confidence"],
                            character_confidences=row["character_confidences"],
                        )
                    )
        if any("paired_text_line_ids" in state for state in states):
            paired_to = {
                text_line_id: UUID(state["id"])
                for state in states
                for text_line_id in state.get("paired_text_line_ids", [])
            }
            text_lines = (
                (
                    await session.execute(
                        select(PageTranscriptionLine).where(
                            PageTranscriptionLine.part_id == part_id
                        )
                    )
                )
                .scalars()
                .all()
            )
            for text_line in text_lines:
                text_line.paired_line_id = paired_to.get(str(text_line.id))
        await session.commit()
        session.expire_all()
        return await self._documents.list_part_lines(session, part_id)

    @staticmethod
    async def _pairings(session: AsyncSession, part_id: UUID) -> dict[UUID, list[str]]:
        """The page-text lines paired to each line of the part."""
        rows = await session.execute(
            select(PageTranscriptionLine.id, PageTranscriptionLine.paired_line_id).where(
                PageTranscriptionLine.part_id == part_id,
                PageTranscriptionLine.paired_line_id.is_not(None),
            )
        )
        pairings: dict[UUID, list[str]] = {}
        for text_line_id, line_id in rows.all():
            pairings.setdefault(line_id, []).append(str(text_line_id))
        return pairings

    async def _require_part(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
    ) -> None:
        document = await self._document_service.get_document(session, user, project_id, document_id)
        part = await self._documents.get_part(session, part_id)
        if part is None or part.document_id != document.id:
            raise NotFoundError("Part not found")

    async def _snapshot_or_404(
        self, session: AsyncSession, part_id: UUID, snapshot_id: UUID
    ) -> AnnotationHistorySnapshot:
        snapshot = await session.get(AnnotationHistorySnapshot, snapshot_id)
        if snapshot is None or snapshot.part_id != part_id:
            raise NotFoundError("History snapshot not found")
        return snapshot

    async def _prune_snapshots(
        self, session: AsyncSession, part_id: UUID, purpose: str = "manual"
    ) -> None:
        result = await session.execute(
            select(AnnotationHistorySnapshot.id)
            .where(AnnotationHistorySnapshot.part_id == part_id, _purpose_is(purpose))
            .order_by(
                AnnotationHistorySnapshot.created_at.desc(), AnnotationHistorySnapshot.id.desc()
            )
            .offset(HISTORY_RETENTION_LIMIT)
        )
        snapshot_ids = list(result.scalars().all())
        if snapshot_ids:
            await session.execute(
                delete(AnnotationHistorySnapshot).where(
                    AnnotationHistorySnapshot.id.in_(snapshot_ids)
                )
            )

    def _line_state(
        self, line: Line, pairings: dict[UUID, list[str]] | None = None
    ) -> SnapshotLineState:
        ground_truth = next(
            (
                transcription
                for transcription in line.transcriptions
                if transcription.transcription.kind == TranscriptionKind.ground_truth
            ),
            None,
        )
        return {
            "id": str(line.id),
            "block_id": str(line.block_id) if line.block_id is not None else None,
            "order": line.order,
            "kind": line.kind.value,
            "points": line.points,
            "baseline": line.baseline,
            "mask": line.mask,
            "source": line.source.value,
            "source_metadata": line.source_metadata,
            "kraken_ceiling": line.kraken_ceiling,
            "approved_text": ground_truth.text if ground_truth is not None else None,
            # The model origin (ADR 0013). Without it a restored proposal comes back as
            # a line nobody can trace to its run, and the diff reports it as deleted
            # and added at once instead of unchanged.
            "segmentation_run_id": (
                str(line.segmentation_run_id) if line.segmentation_run_id is not None else None
            ),
            "run_external_id": line.run_external_id,
            "model_rows": [
                {
                    "transcription_id": str(entry.transcription_id),
                    "text": entry.text,
                    "confidence": entry.confidence,
                    "character_confidences": entry.character_confidences,
                }
                for entry in line.transcriptions
                if entry.transcription.kind == TranscriptionKind.model
            ],
            "paired_text_line_ids": (pairings or {}).get(line.id, []),
        }
