"""Merging the lines a human picked, rather than the pair a detector offered.

Three things are asserted here. The geometry: one outline that covers every
piece, one baseline read left to right, and the flag that stops a re-segment
from undoing the whole thing. The identity rule: which row keeps its id, and
therefore which pairing survives. And the text rule (ADR 0014): every layer's
text on the selection is joined onto the survivor, so nothing is discarded and
there is no conflict to ask about.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from backend.annotation.application.line_merge_service import (
    MAX_MERGE_LINES,
    LineMergeService,
)
from backend.core.exceptions import NotFoundError, ValidationError
from backend.document.application.reading_order import block_ranks, region_sequence
from backend.document.infrastructure.orm_models import (
    Line,
    LineTranscription,
    Transcription,
    TranscriptionKind,
)

# -- fakes ---------------------------------------------------------------

# The merge stamps ``updated_by`` on the surviving line, so the caller needs an
# id; nothing else about the user is read.
_USER = SimpleNamespace(id=uuid.uuid4())


class _Session:
    """Deletes really remove the row, so the list the service answers with is real."""

    def __init__(self, repository: _Repository | None = None) -> None:
        self.deleted: list[object] = []
        self.commits = 0
        self.repository = repository

    async def delete(self, item: object) -> None:
        self.deleted.append(item)
        if self.repository is not None:
            self.repository.lines = [line for line in self.repository.lines if line is not item]

    async def commit(self) -> None:
        self.commits += 1


class _Part:
    def __init__(self) -> None:
        self.id = uuid.uuid4()
        self.document_id = uuid.uuid4()


class _Repository:
    def __init__(self, part: _Part, lines: list[Line]) -> None:
        self._part = part
        self.lines = lines
        self.paired: set[uuid.UUID] = set()
        self.locks = 0
        self.blocks: list = []

    async def list_part_lines(self, _session, _part_id) -> list[Line]:
        return sorted(self.lines, key=lambda line: line.order)

    async def get_part(self, _session, _part_id):
        return self._part

    async def paired_line_ids(self, _session, _part_id) -> set[uuid.UUID]:
        return self.paired

    async def lock_part(self, _session, _part_id) -> None:
        self.locks += 1

    async def list_part_blocks(self, _session, _part_id) -> list:
        return self.blocks


class _DocumentService:
    def __init__(self, part: _Part) -> None:
        self._part = part

    async def get_document(self, _session, _user, _project_id, _document_id):
        class _Doc:
            id = self._part.document_id

        return _Doc()


class _RefusingDocumentService:
    def __init__(self, error: Exception) -> None:
        self._error = error

    async def get_document(self, _session, _user, _project_id, _document_id):
        raise self._error


# -- builders ------------------------------------------------------------


def _line(
    x0: float,
    x1: float,
    y: float,
    *,
    order: int,
    height: float = 100.0,
    text: str = "",
    kind: TranscriptionKind = TranscriptionKind.ground_truth,
    baseline: bool = True,
    layer: Transcription | None = None,
    confidence: float | None = None,
    scores: list[float] | None = None,
) -> Line:
    top, bottom = y - height / 2, y + height / 2
    line = Line(
        id=uuid.uuid4(),
        part_id=uuid.uuid4(),
        order=order,
        baseline={"points": [[x0, bottom], [x1, bottom]]} if baseline else {},
        points=[[x0, top], [x1, top], [x1, bottom], [x0, bottom]],
        manual_geometry=False,
    )
    line.transcriptions = []
    if text:
        layer = layer or Transcription(
            id=uuid.uuid4(), document_id=uuid.uuid4(), name="Layer", kind=kind
        )
        entry = LineTranscription(
            id=uuid.uuid4(),
            line_id=line.id,
            transcription_id=layer.id,
            text=text,
            confidence=confidence,
            character_confidences=scores,
        )
        entry.transcription = layer
        line.transcriptions = [entry]
    return line


def _layer(kind: TranscriptionKind) -> Transcription:
    return Transcription(id=uuid.uuid4(), document_id=uuid.uuid4(), name="Layer", kind=kind)


def _row(line: Line, layer: Transcription) -> LineTranscription | None:
    return next((row for row in line.transcriptions if row.transcription is layer), None)


def _service(lines: list[Line]):
    part = _Part()
    repo = _Repository(part, lines)
    service = LineMergeService(documents=repo, document_service=_DocumentService(part))
    return service, repo, part, _Session(repo)


async def _merge(service, part, session, line_ids):
    return await service.merge_lines(
        session,
        _USER,
        uuid.uuid4(),
        uuid.uuid4(),
        part.id,
        line_ids,
    )


# -- geometry ------------------------------------------------------------


class TestGeometry:
    @pytest.mark.asyncio
    async def test_the_merged_outline_covers_every_piece_and_the_gaps_between_them(self) -> None:
        pieces = [
            _line(300.0, 600.0, 500.0, order=0),
            _line(700.0, 900.0, 500.0, order=1),
            _line(1000.0, 1100.0, 500.0, order=2),
        ]
        service, _repo, part, session = _service(list(pieces))

        await _merge(service, part, session, [piece.id for piece in pieces])

        merged = pieces[0]
        xs = [point[0] for point in merged.points]
        ys = [point[1] for point in merged.points]
        assert min(xs) == 300.0
        assert max(xs) == 1100.0
        assert min(ys) == 450.0
        assert max(ys) == 550.0

    @pytest.mark.asyncio
    async def test_the_mask_is_rewritten_with_the_outline_rather_than_left_behind(self) -> None:
        """A stale mask is a bounding box around the piece the row used to be."""
        first = _line(300.0, 600.0, 500.0, order=0)
        second = _line(700.0, 900.0, 500.0, order=1)
        first.mask = {"points": list(first.points)}
        service, _repo, part, session = _service([first, second])

        await _merge(service, part, session, [first.id, second.id])

        assert first.mask == {"points": first.points}

    @pytest.mark.asyncio
    async def test_the_merged_line_is_marked_manual_so_a_resegment_cannot_undo_it(self) -> None:
        first = _line(300.0, 600.0, 500.0, order=0)
        second = _line(700.0, 900.0, 500.0, order=1)
        service, _repo, part, session = _service([first, second])

        await _merge(service, part, session, [first.id, second.id])

        assert first.manual_geometry is True

    @pytest.mark.asyncio
    async def test_the_merged_line_records_the_editor_and_keeps_its_origin(self) -> None:
        """ADR 0013: a merge is a human edit, so it names the editor, and the
        survivor is still the line the model proposed."""
        first = _line(300.0, 600.0, 500.0, order=0)
        second = _line(700.0, 900.0, 500.0, order=1)
        run_id = uuid.uuid4()
        first.segmentation_run_id = run_id
        first.run_external_id = "l0"
        service, _repo, part, session = _service([first, second])

        await _merge(service, part, session, [first.id, second.id])

        assert first.updated_by == _USER.id
        assert first.segmentation_run_id == run_id
        assert first.run_external_id == "l0"

    @pytest.mark.asyncio
    async def test_the_baselines_are_joined_left_to_right(self) -> None:
        # Named right to left, so a merge that simply concatenated would show it.
        right = _line(700.0, 900.0, 500.0, order=1)
        left = _line(300.0, 600.0, 500.0, order=0)
        service, _repo, part, session = _service([left, right])

        await _merge(service, part, session, [right.id, left.id])

        xs = [point[0] for point in left.baseline["points"]]
        assert xs == sorted(xs)
        assert xs[0] == 300.0
        assert xs[-1] == 900.0

    @pytest.mark.asyncio
    async def test_a_piece_with_no_baseline_contributes_nothing_to_the_merged_one(self) -> None:
        line = _line(300.0, 600.0, 500.0, order=0)
        blot = _line(700.0, 730.0, 500.0, order=1, baseline=False)
        service, _repo, part, session = _service([line, blot])

        await _merge(service, part, session, [line.id, blot.id])

        assert [point[0] for point in line.baseline["points"]] == [300.0, 600.0]

    @pytest.mark.asyncio
    async def test_a_selection_where_nothing_has_a_baseline_leaves_the_merged_one_empty(
        self,
    ) -> None:
        first = _line(300.0, 600.0, 500.0, order=0, baseline=False)
        second = _line(700.0, 900.0, 500.0, order=1, baseline=False)
        service, _repo, part, session = _service([first, second])

        await _merge(service, part, session, [first.id, second.id])

        assert first.baseline == {"points": []}


# -- identity and text ---------------------------------------------------


class TestSurvivor:
    @pytest.mark.asyncio
    async def test_with_nothing_written_on_any_of_them_the_first_in_reading_order_survives(
        self,
    ) -> None:
        pieces = [_line(300.0 + n * 400, 600.0 + n * 400, 500.0, order=n) for n in range(3)]
        service, _repo, part, session = _service(list(pieces))

        lines = await _merge(service, part, session, [pieces[2].id, pieces[0].id, pieces[1].id])

        assert [line.id for line in lines] == [pieces[0].id]
        assert session.deleted == [pieces[1], pieces[2]]

    @pytest.mark.asyncio
    async def test_the_one_line_carrying_ground_truth_survives_even_from_the_middle(self) -> None:
        first = _line(300.0, 600.0, 500.0, order=0)
        keeper = _line(700.0, 900.0, 500.0, order=1, text="alpha")
        last = _line(1000.0, 1100.0, 500.0, order=2)
        service, _repo, part, session = _service([first, keeper, last])

        lines = await _merge(service, part, session, [first.id, keeper.id, last.id])

        assert [line.id for line in lines] == [keeper.id]
        assert session.deleted == [first, last]

    @pytest.mark.asyncio
    async def test_a_pairing_with_no_ground_truth_layer_still_makes_a_line_the_survivor(
        self,
    ) -> None:
        """The pairing is a decision recorded outside the transcription layers."""
        first = _line(300.0, 600.0, 500.0, order=0)
        paired = _line(700.0, 900.0, 500.0, order=1)
        service, repo, part, session = _service([first, paired])
        repo.paired = {paired.id}

        lines = await _merge(service, part, session, [first.id, paired.id])

        assert [line.id for line in lines] == [paired.id]

    @pytest.mark.asyncio
    async def test_machine_text_is_not_human_work_and_does_not_decide_the_survivor(self) -> None:
        """Every line has a prediction after one OCR run; that cannot be a conflict."""
        first = _line(300.0, 600.0, 500.0, order=0, text="alpha", kind=TranscriptionKind.model)
        second = _line(700.0, 900.0, 500.0, order=1, text="beta", kind=TranscriptionKind.model)
        service, _repo, part, session = _service([first, second])

        lines = await _merge(service, part, session, [first.id, second.id])

        assert [line.id for line in lines] == [first.id]

    @pytest.mark.asyncio
    async def test_a_paired_line_survives_ahead_of_an_earlier_line_with_ground_truth(
        self,
    ) -> None:
        written = _line(300.0, 600.0, 500.0, order=0, text="alpha")
        paired = _line(700.0, 900.0, 500.0, order=1)
        service, repo, part, session = _service([written, paired])
        repo.paired = {paired.id}

        lines = await _merge(service, part, session, [written.id, paired.id])

        assert [line.id for line in lines] == [paired.id]

    @pytest.mark.asyncio
    async def test_with_several_written_lines_the_first_in_reading_order_survives(self) -> None:
        first = _line(300.0, 600.0, 500.0, order=0)
        second = _line(700.0, 900.0, 500.0, order=1, text="alpha")
        third = _line(1000.0, 1100.0, 500.0, order=2, text="beta")
        service, _repo, part, session = _service([first, second, third])

        lines = await _merge(service, part, session, [third.id, first.id, second.id])

        assert [line.id for line in lines] == [second.id]
        assert session.deleted == [first, third]


class TestTextJoin:
    @pytest.mark.asyncio
    async def test_ground_truth_is_joined_in_reading_order_with_one_space(self) -> None:
        truth = _layer(TranscriptionKind.ground_truth)
        first = _line(300.0, 600.0, 500.0, order=0, text="alpha ", layer=truth)
        blank = _line(700.0, 900.0, 500.0, order=1, text="   ", layer=truth)
        last = _line(1000.0, 1100.0, 500.0, order=2, text=" gamma", layer=truth)
        service, _repo, part, session = _service([first, blank, last])

        await _merge(service, part, session, [last.id, blank.id, first.id])

        rows = [row for row in first.transcriptions if row.transcription is truth]
        assert len(rows) == 1
        assert rows[0].text == "alpha gamma"
        assert rows[0].id == first.transcriptions[0].id

    @pytest.mark.asyncio
    async def test_ground_truth_lands_on_a_paired_survivor_that_had_none(self) -> None:
        truth = _layer(TranscriptionKind.ground_truth)
        first = _line(300.0, 600.0, 500.0, order=0, text="alpha", layer=truth)
        paired = _line(700.0, 900.0, 500.0, order=1)
        last = _line(1000.0, 1100.0, 500.0, order=2, text="gamma", layer=truth)
        service, repo, part, session = _service([first, paired, last])
        repo.paired = {paired.id}

        await _merge(service, part, session, [first.id, paired.id, last.id])

        assert _row(paired, truth).text == "alpha gamma"

    @pytest.mark.asyncio
    async def test_the_survivors_accepted_from_reference_is_kept(self) -> None:
        truth = _layer(TranscriptionKind.ground_truth)
        seed = uuid.uuid4()
        first = _line(300.0, 600.0, 500.0, order=0, text="alpha", layer=truth)
        first.transcriptions[0].seeded_from_transcription_id = seed
        last = _line(1000.0, 1100.0, 500.0, order=1, text="gamma", layer=truth)
        service, _repo, part, session = _service([first, last])

        await _merge(service, part, session, [first.id, last.id])

        assert _row(first, truth).seeded_from_transcription_id == seed

    @pytest.mark.asyncio
    async def test_each_model_layer_is_joined_with_scores_and_a_weighted_confidence(
        self,
    ) -> None:
        model = _layer(TranscriptionKind.model)
        first = _line(
            300.0,
            600.0,
            500.0,
            order=0,
            text="ab",
            layer=model,
            confidence=0.9,
            scores=[0.9, 0.8],
        )
        last = _line(
            700.0,
            900.0,
            500.0,
            order=1,
            text="cdef",
            layer=model,
            confidence=0.6,
            scores=[0.7, 0.6, 0.5, 0.6],
        )
        service, _repo, part, session = _service([first, last])

        await _merge(service, part, session, [first.id, last.id])

        row = _row(first, model)
        assert row.text == "ab cdef"
        assert row.character_confidences == [0.9, 0.8, 0.7, 0.7, 0.6, 0.5, 0.6]
        assert row.confidence == pytest.approx((0.9 * 2 + 0.6 * 4) / 6)

    @pytest.mark.asyncio
    async def test_a_piece_without_scores_leaves_the_joined_scores_null(self) -> None:
        model = _layer(TranscriptionKind.model)
        first = _line(300.0, 600.0, 500.0, order=0, text="ab", layer=model, scores=[0.9, 0.8])
        last = _line(700.0, 900.0, 500.0, order=1, text="cd", layer=model, confidence=0.5)
        service, _repo, part, session = _service([first, last])

        await _merge(service, part, session, [first.id, last.id])

        row = _row(first, model)
        assert row.text == "ab cd"
        assert row.character_confidences is None
        assert row.confidence == 0.5

    @pytest.mark.asyncio
    async def test_a_model_layer_only_on_a_removed_line_is_carried_to_the_survivor(
        self,
    ) -> None:
        truth = _layer(TranscriptionKind.ground_truth)
        model = _layer(TranscriptionKind.model)
        survivor = _line(300.0, 600.0, 500.0, order=0, text="alpha", layer=truth)
        other = _line(
            700.0,
            900.0,
            500.0,
            order=1,
            text="beta",
            layer=model,
            confidence=0.4,
            scores=[0.4, 0.4, 0.4, 0.4],
        )
        service, _repo, part, session = _service([survivor, other])

        await _merge(service, part, session, [survivor.id, other.id])

        row = _row(survivor, model)
        assert (row.text, row.confidence, row.character_confidences) == (
            "beta",
            0.4,
            [0.4, 0.4, 0.4, 0.4],
        )
        assert _row(survivor, truth).text == "alpha"


# -- ordering and guards -------------------------------------------------


class TestOrderAndGuards:
    @pytest.mark.asyncio
    async def test_the_merged_line_takes_the_topmost_position_and_the_rest_close_up(self) -> None:
        page = [_line(300.0, 600.0, 400.0 + n * 120, order=n) for n in range(6)]
        keeper = page[3]
        keeper.transcriptions = _line(0, 1, 0, order=0, text="alpha").transcriptions
        service, _repo, part, session = _service(list(page))

        lines = await _merge(service, part, session, [page[1].id, page[3].id])

        assert [line.order for line in lines] == [0, 1, 2, 3, 4]
        assert [line.id for line in lines] == [
            page[0].id,
            keeper.id,
            page[2].id,
            page[4].id,
            page[5].id,
        ]

    @pytest.mark.asyncio
    async def test_a_merge_across_regions_keeps_the_page_numbered_region_first(self) -> None:
        # Two regions. The survivor carries text, so it is the later region's line,
        # yet the merged line starts where the earlier region's piece started.
        left = SimpleNamespace(id=uuid.uuid4(), order=0)
        right = SimpleNamespace(id=uuid.uuid4(), order=1)
        a0 = _line(300.0, 600.0, 400.0, order=0)
        a1 = _line(300.0, 600.0, 520.0, order=1)
        b0 = _line(700.0, 900.0, 520.0, order=2, text="alpha")
        b1 = _line(700.0, 900.0, 640.0, order=3)
        for line, block in ((a0, left), (a1, left), (b0, right), (b1, right)):
            line.block_id = block.id
        service, repo, part, session = _service([a0, a1, b0, b1])
        repo.blocks = [right, left]

        lines = await _merge(service, part, session, [a1.id, b0.id])

        assert b0.block_id == left.id
        assert [line.id for line in lines] == [a0.id, b0.id, b1.id]
        assert [line.order for line in lines] == [0, 1, 2]
        assert region_sequence(lines, block_ranks([left, right])) == lines

    @pytest.mark.asyncio
    async def test_the_part_is_locked_before_the_rows_are_read(self) -> None:
        first = _line(300.0, 600.0, 500.0, order=0)
        second = _line(700.0, 900.0, 500.0, order=1)
        service, repo, part, session = _service([first, second])

        await _merge(service, part, session, [first.id, second.id])

        assert repo.locks == 1

    @pytest.mark.asyncio
    async def test_one_line_is_not_a_merge(self) -> None:
        only = _line(300.0, 600.0, 500.0, order=0)
        service, _repo, part, session = _service([only])

        with pytest.raises(ValidationError):
            await _merge(service, part, session, [only.id])

    @pytest.mark.asyncio
    async def test_the_same_line_named_twice_is_refused_rather_than_merged_with_itself(
        self,
    ) -> None:
        first = _line(300.0, 600.0, 500.0, order=0)
        second = _line(700.0, 900.0, 500.0, order=1)
        service, _repo, part, session = _service([first, second])

        with pytest.raises(ValidationError):
            await _merge(service, part, session, [first.id, first.id])

    @pytest.mark.asyncio
    async def test_a_selection_past_the_cap_is_refused(self) -> None:
        page = [_line(300.0, 600.0, 400.0 + n * 120, order=n) for n in range(MAX_MERGE_LINES + 1)]
        service, _repo, part, session = _service(list(page))

        with pytest.raises(ValidationError):
            await _merge(service, part, session, [line.id for line in page])

    @pytest.mark.asyncio
    async def test_an_id_from_another_page_is_a_not_found_and_nothing_is_written(self) -> None:
        first = _line(300.0, 600.0, 500.0, order=0)
        second = _line(700.0, 900.0, 500.0, order=1)
        service, _repo, part, session = _service([first, second])

        with pytest.raises(NotFoundError):
            await _merge(service, part, session, [first.id, uuid.uuid4()])

        assert session.deleted == []
        assert session.commits == 0

    @pytest.mark.asyncio
    async def test_the_access_check_runs_before_the_lock_is_taken(self) -> None:
        """A caller who cannot read the part must not be able to hold its row."""
        first = _line(300.0, 600.0, 500.0, order=0)
        second = _line(700.0, 900.0, 500.0, order=1)
        part = _Part()
        repo = _Repository(part, [first, second])
        service = LineMergeService(
            documents=repo,
            document_service=_RefusingDocumentService(NotFoundError("Document not found")),
        )

        with pytest.raises(NotFoundError):
            await _merge(service, part, _Session(repo), [first.id, second.id])

        assert repo.locks == 0
