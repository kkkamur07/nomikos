"""The text layers of a line, read and joined for the manual merge and split.

A merge folds several rows into one, and ADR 0014 says no text goes with the
rows that are deleted: every layer is joined onto the survivor in reading
order, one space between pieces. Ground truth goes through
:class:`GroundTruthText`, the one writer of that layer. Model layers (ADR 0013)
are written here, because they are the model's output carried over, not a human
edit: their confidences are recombined rather than cleared.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from backend.document.application.ground_truth import GroundTruthText
from backend.document.infrastructure.orm_models import (
    Line,
    LineTranscription,
    Transcription,
    TranscriptionKind,
)
from backend.project.application.tags import join_text_tags


def _rows(line: Line, kind: TranscriptionKind) -> list[LineTranscription]:
    return [
        row
        for row in (line.transcriptions or [])
        if row.transcription is not None and row.transcription.kind == kind
    ]


def _has_text(row: LineTranscription) -> bool:
    return isinstance(row.text, str) and bool(row.text.strip())


def ground_truth_row(line: Line) -> LineTranscription | None:
    rows = _rows(line, TranscriptionKind.ground_truth)
    return rows[0] if rows else None


def ground_truth_text(line: Line) -> str:
    """The line's non-blank ground truth, or an empty string."""
    row = ground_truth_row(line)
    return row.text if row is not None and _has_text(row) else ""


def first_model_text(line: Line) -> str:
    """The first non-blank model layer on the line, or an empty string."""
    return next((row.text for row in _rows(line, TranscriptionKind.model) if _has_text(row)), "")


def _trimmed(row: LineTranscription) -> tuple[str, list[float] | None]:
    """Text without surrounding whitespace, and its scores cut to match (or None)."""
    text = row.text
    stripped = text.strip()
    scores = row.character_confidences
    if scores is None or len(scores) != len(text):
        return stripped, None
    lead = len(text) - len(text.lstrip())
    return stripped, list(scores[lead : lead + len(stripped)])


def join_scored(rows: list[LineTranscription]) -> tuple[str, float | None, list[float] | None]:
    """Join model rows with one space: text, line confidence, per-character scores.

    The inserted space scores as the lower of its two neighbours, so a join never
    reads as more certain than either side of it. Per-character scores are null
    when any piece lacks them, since a partial list no longer lines up with the
    text. The line confidence is the mean of the pieces that have one, weighted
    by their length.
    """
    if len(rows) == 1:
        only = rows[0]
        return only.text, only.confidence, only.character_confidences
    texts: list[str] = []
    scores: list[float] | None = []
    weighted = 0.0
    weight = 0
    for row in rows:
        text, piece_scores = _trimmed(row)
        if scores is not None and piece_scores is not None:
            if scores:
                scores.append(min(scores[-1], piece_scores[0]))
            scores.extend(piece_scores)
        else:
            scores = None
        texts.append(text)
        if row.confidence is not None:
            weighted += row.confidence * len(text)
            weight += len(text)
    confidence = weighted / weight if weight else None
    return " ".join(texts), confidence, scores


async def join_onto(
    session: AsyncSession,
    ground_truth: GroundTruthText,
    survivor: Line,
    selected: list[Line],
) -> None:
    """Every layer's text on ``selected`` (reading order) joined onto ``survivor``."""
    truth = [row for line in selected if (row := ground_truth_row(line)) and _has_text(row)]
    if truth and not (len(truth) == 1 and truth[0] in (survivor.transcriptions or [])):
        text = " ".join(row.text.strip() for row in truth)
        # Each piece's inline tags move to where its text lands (ADR 0015).
        spans = join_text_tags((row.text, row.text_tags or []) for row in truth)
        await ground_truth.write(session, survivor, truth[0].transcription, text, spans)

    layers: dict[UUID, Transcription] = {}
    for line in selected:
        for row in _rows(line, TranscriptionKind.model):
            layers.setdefault(row.transcription.id, row.transcription)
    for layer_id, layer in layers.items():
        pieces = [
            row
            for line in selected
            for row in _rows(line, TranscriptionKind.model)
            if row.transcription.id == layer_id and _has_text(row)
        ]
        target = next(
            (
                row
                for row in survivor.transcriptions
                if row.transcription is not None and row.transcription.id == layer_id
            ),
            None,
        )
        if not pieces or (len(pieces) == 1 and pieces[0] is target):
            continue
        text, confidence, scores = join_scored(pieces)
        if target is None:
            survivor.transcriptions.append(
                LineTranscription(
                    transcription=layer,
                    text=text,
                    confidence=confidence,
                    character_confidences=scores,
                )
            )
        else:
            target.text = text
            target.confidence = confidence
            target.character_confidences = scores


__all__ = [
    "first_model_text",
    "ground_truth_row",
    "ground_truth_text",
    "join_onto",
    "join_scored",
]
