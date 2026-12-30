"""Model per region: schemas, layout validation, and multi-model transcription dispatch."""

from __future__ import annotations

import uuid

import pytest

from backend.core.exceptions import ConflictError, NotFoundError, ValidationError
from backend.document.api.documents.layout import block_response
from backend.document.api.schemas import BlockCreateRequest, BlockPatchRequest, BlockResponse
from backend.document.application.document_access import DocumentAccess
from backend.document.application.document_batch_service import DocumentBatchService
from backend.document.application.document_job_enqueue import DocumentJobEnqueueService
from backend.document.application.layout_service import LayoutService
from backend.document.application.patch_fields import BLOCK_PATCH_FIELDS
from backend.document.infrastructure.orm_models import Block, Document, DocumentPart, Line
from backend.jobs.infrastructure.orm_models import JobStatus, JobType
from backend.ml.application.model_service import ResolvedModelBinding
from backend.ml.domain.execution import ExecutionRequest, ExecutionTarget
from backend.ml.infrastructure.orm_models import InferenceModel, InferenceTask, ModelBinding
from backend.project.infrastructure.orm_models import Project
from backend.users.infrastructure.orm_models import User

CLOUD_AVAILABLE = ExecutionRequest(
    preferred=ExecutionTarget.cloud,
    available=frozenset({ExecutionTarget.cloud}),
)


class _Session:
    def __init__(self) -> None:
        self.added: list[object] = []
        self.commits = 0
        self.refreshed: list[object] = []

    def add(self, item: object) -> None:
        self.added.append(item)

    async def commit(self) -> None:
        self.commits += 1

    async def refresh(self, item: object) -> None:
        self.refreshed.append(item)

    async def scalars(self, _stmt):
        return []


class _ProjectRepo:
    def __init__(self, project: Project) -> None:
        self._project = project

    async def get_by_id(self, _session, project_id):
        return self._project if self._project.id == project_id else None


class _DocumentRepo:
    def __init__(
        self,
        document: Document,
        part: DocumentPart,
        *,
        blocks: list[Block] | None = None,
        lines: list[Line] | None = None,
    ) -> None:
        self._document = document
        self._part = part
        self._blocks = blocks if blocks is not None else []
        self._lines = lines if lines is not None else []

    async def get_by_id(self, _session, document_id):
        return self._document if self._document.id == document_id else None

    async def get_part(self, _session, part_id):
        return self._part if self._part.id == part_id else None

    async def lock_part(self, _session, _part_id):
        return None

    async def list_part_blocks(self, _session, part_id):
        return [block for block in self._blocks if block.part_id == part_id]

    async def get_block_in_part(self, _session, part_id, block_id):
        return next(
            (b for b in self._blocks if b.part_id == part_id and b.id == block_id),
            None,
        )

    async def list_part_lines(self, _session, part_id):
        return [line for line in self._lines if line.part_id == part_id]


class _InferenceModels:
    def __init__(
        self,
        *,
        models: list[InferenceModel] | None = None,
        resolved: ResolvedModelBinding | None = None,
    ) -> None:
        self._models = {model.id: model for model in (models or [])}
        self._resolved = resolved

    async def get_model_for_task(self, _session, model_id, task):
        model = self._models.get(model_id)
        if model is None:
            raise NotFoundError("Inference model not found")
        if model.task != task:
            raise ValidationError("Model task does not match binding task")
        return model

    async def resolve_for_part(self, _session, _user, _project_id, _document_id, _part_id, *, task):
        if self._resolved is None:
            raise NotFoundError(f"No {task.value} model binding found")
        return self._resolved


def _user(user_id: uuid.UUID | None = None) -> User:
    return User(
        id=user_id or uuid.uuid4(),
        email="scribe@example.org",
        username="scribe",
        hashed_password="x",
    )


def _model(
    task: InferenceTask,
    name: str = "model",
    defaults: dict | None = None,
    provider: str = "kraken",
) -> InferenceModel:
    return InferenceModel(
        id=uuid.uuid4(),
        name=name,
        provider=provider,
        task=task,
        artifact_ref=f"registry://{name}?tag=stable",
        default_params=defaults if defaults is not None else {},
    )


def _binding(model: InferenceModel, effective: dict | None = None) -> ResolvedModelBinding:
    binding = ModelBinding(id=uuid.uuid4(), task=model.task, model_id=model.id)
    return ResolvedModelBinding(
        binding=binding,
        model=model,
        effective_params=effective if effective is not None else dict(model.default_params or {}),
    )


def _make_context():
    owner_id = uuid.uuid4()
    user = _user(owner_id)
    project = Project(id=uuid.uuid4(), name="Multilingual MS", owner_id=owner_id)
    project.shared_users = []
    document = Document(id=uuid.uuid4(), project_id=project.id, name="Bilingual Folio")
    part = DocumentPart(id=uuid.uuid4(), document_id=document.id, order=0, image_key="p0.webp")
    document.parts = [part]
    return user, project, document, part


# --- Schemas & response mapping ---


def test_block_schemas_support_optional_transcribe_model_id() -> None:
    model_id = uuid.uuid4()
    created = BlockCreateRequest.model_validate(
        {"box": {"points": []}, "transcribe_model_id": str(model_id)}
    )
    assert created.transcribe_model_id == model_id

    default_create = BlockCreateRequest.model_validate({"box": {"points": []}})
    assert default_create.transcribe_model_id is None

    assert BlockPatchRequest.model_validate({"transcribe_model_id": None}).model_dump(
        exclude_unset=True
    ) == {"transcribe_model_id": None}
    assert BlockPatchRequest.model_validate({"transcribe_model_id": str(model_id)}).model_dump(
        exclude_unset=True
    ) == {"transcribe_model_id": model_id}
    assert BlockPatchRequest.model_validate({"label": "4v"}).model_dump(exclude_unset=True) == {
        "label": "4v"
    }
    assert "transcribe_model_id" in BLOCK_PATCH_FIELDS
    assert "transcribe_model_id" in BlockResponse.model_fields


def test_block_response_serializes_transcribe_model_id() -> None:
    from datetime import UTC, datetime

    model_id = uuid.uuid4()
    block = Block(
        id=uuid.uuid4(),
        part_id=uuid.uuid4(),
        order=0,
        box={"points": []},
        manual_geometry=True,
        label="Syriac col",
        tag_id=None,
        transcribe_model_id=model_id,
        created_at=datetime.now(UTC),
    )
    dto = block_response(block)
    assert dto.transcribe_model_id == model_id


# --- LayoutService validation ---


async def test_create_and_patch_block_validate_transcribe_model_id() -> None:
    user, project, document, part = _make_context()
    syriac = _model(InferenceTask.transcribe, "syriac-v2")
    greek = _model(InferenceTask.transcribe, "greek-v2")
    segmenter = _model(InferenceTask.segment, "blla-segment")

    blocks: list[Block] = []
    docs = _DocumentRepo(document, part, blocks=blocks)
    projects = _ProjectRepo(project)
    inference = _InferenceModels(models=[syriac, greek, segmenter])
    layout = LayoutService(
        documents=docs,
        projects=projects,
        access=DocumentAccess(documents=docs, projects=projects),
        inference_models=inference,
    )
    session = _Session()

    created = await layout.create_part_block(
        session,
        user,
        project.id,
        document.id,
        part.id,
        order=0,
        box={"points": [[0, 0], [100, 0], [100, 100], [0, 100]]},
        transcribe_model_id=syriac.id,
    )
    assert created.transcribe_model_id == syriac.id
    blocks.append(created)

    # Patch to a different transcribe model
    patched = await layout.patch_part_block(
        session,
        user,
        project.id,
        document.id,
        part.id,
        created.id,
        transcribe_model_id=greek.id,
    )
    assert patched.transcribe_model_id == greek.id

    # Patch to None clears the override back to default
    cleared = await layout.patch_part_block(
        session,
        user,
        project.id,
        document.id,
        part.id,
        created.id,
        transcribe_model_id=None,
    )
    assert cleared.transcribe_model_id is None

    # Segment model is refused on both create and patch
    with pytest.raises(ValidationError):
        await layout.create_part_block(
            session,
            user,
            project.id,
            document.id,
            part.id,
            order=1,
            box={"points": []},
            transcribe_model_id=segmenter.id,
        )
    with pytest.raises(ValidationError):
        await layout.patch_part_block(
            session,
            user,
            project.id,
            document.id,
            part.id,
            created.id,
            transcribe_model_id=segmenter.id,
        )

    # Unknown model is 404
    with pytest.raises(NotFoundError):
        await layout.patch_part_block(
            session,
            user,
            project.id,
            document.id,
            part.id,
            created.id,
            transcribe_model_id=uuid.uuid4(),
        )


# --- Transcription job dispatch with per-region models ---


async def test_multi_region_page_splits_into_one_job_per_distinct_model() -> None:
    user, project, document, part = _make_context()
    syriac = _model(InferenceTask.transcribe, "syriac-v2", {"beam": 3})
    greek = _model(InferenceTask.transcribe, "greek-v2", {"beam": 5})
    default_model = _model(InferenceTask.transcribe, "armenian-v2", {"beam": 1})

    block_syriac = Block(
        id=uuid.uuid4(), part_id=part.id, order=0, box={}, transcribe_model_id=syriac.id
    )
    block_greek = Block(
        id=uuid.uuid4(), part_id=part.id, order=1, box={}, transcribe_model_id=greek.id
    )
    block_default = Block(
        id=uuid.uuid4(), part_id=part.id, order=2, box={}, transcribe_model_id=None
    )
    l1 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_syriac.id, order=0, baseline={})
    l2 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_syriac.id, order=1, baseline={})
    l3 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_greek.id, order=2, baseline={})
    l4 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_default.id, order=3, baseline={})
    l5 = Line(id=uuid.uuid4(), part_id=part.id, block_id=None, order=4, baseline={})

    docs = _DocumentRepo(
        document,
        part,
        blocks=[block_syriac, block_greek, block_default],
        lines=[l1, l2, l3, l4, l5],
    )
    projects = _ProjectRepo(project)
    inference = _InferenceModels(
        models=[syriac, greek, default_model],
        resolved=_binding(default_model, {"beam": 2}),
    )
    service = DocumentJobEnqueueService(
        documents=docs,
        projects=projects,
        access=DocumentAccess(documents=docs, projects=projects),
        inference_models=inference,
    )
    session = _Session()

    jobs = await service.enqueue_transcribe_part_jobs(
        session,
        user,
        project.id,
        document.id,
        part.id,
        execution=CLOUD_AVAILABLE,
    )

    assert len(jobs) == 3
    assert session.commits == 1
    assert session.added == jobs
    assert [(j.type, j.status) for j in jobs] == [
        (JobType.transcribe, JobStatus.pending),
        (JobType.transcribe, JobStatus.pending),
        (JobType.transcribe, JobStatus.pending),
    ]

    assert jobs[0].model_id == syriac.id
    assert jobs[0].binding_id is None
    assert jobs[0].payload["ml_params"] == {"beam": 3}
    assert jobs[0].payload["line_ids"] == [str(l1.id), str(l2.id)]

    assert jobs[1].model_id == greek.id
    assert jobs[1].binding_id is None
    assert jobs[1].payload["ml_params"] == {"beam": 5}
    assert jobs[1].payload["line_ids"] == [str(l3.id)]

    assert jobs[2].model_id == default_model.id
    assert jobs[2].binding_id is not None
    assert jobs[2].payload["ml_params"] == {"beam": 2}
    assert jobs[2].payload["line_ids"] == [str(l4.id), str(l5.id)]


async def test_region_override_wins_over_explicit_page_model_id() -> None:
    """The page editor toolbar always sends the page/project model_id; region overrides
    must still win for lines inside that region while unassigned lines use model_id."""
    user, project, document, part = _make_context()
    syriac = _model(InferenceTask.transcribe, "syriac-v2")
    greek = _model(InferenceTask.transcribe, "greek-v2")

    block_greek = Block(
        id=uuid.uuid4(), part_id=part.id, order=0, box={}, transcribe_model_id=greek.id
    )
    l_greek = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_greek.id, order=0, baseline={})
    l_loose = Line(id=uuid.uuid4(), part_id=part.id, block_id=None, order=1, baseline={})

    docs = _DocumentRepo(document, part, blocks=[block_greek], lines=[l_greek, l_loose])
    projects = _ProjectRepo(project)
    inference = _InferenceModels(models=[syriac, greek])
    service = DocumentJobEnqueueService(
        documents=docs,
        projects=projects,
        access=DocumentAccess(documents=docs, projects=projects),
        inference_models=inference,
    )
    session = _Session()

    jobs = await service.enqueue_transcribe_part_jobs(
        session,
        user,
        project.id,
        document.id,
        part.id,
        execution=CLOUD_AVAILABLE,
        model_id=syriac.id,
    )

    assert len(jobs) == 2
    assert jobs[0].model_id == greek.id
    assert jobs[0].payload["line_ids"] == [str(l_greek.id)]
    assert jobs[1].model_id == syriac.id
    assert jobs[1].payload["line_ids"] == [str(l_loose.id)]


async def test_all_lines_in_single_overridden_region_needs_no_default_binding() -> None:
    user, project, document, part = _make_context()
    greek = _model(InferenceTask.transcribe, "greek-v2")
    block_greek = Block(
        id=uuid.uuid4(), part_id=part.id, order=0, box={}, transcribe_model_id=greek.id
    )
    l1 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_greek.id, order=0, baseline={})
    l2 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_greek.id, order=1, baseline={})

    docs = _DocumentRepo(document, part, blocks=[block_greek], lines=[l1, l2])
    projects = _ProjectRepo(project)
    inference = _InferenceModels(models=[greek], resolved=None)
    service = DocumentJobEnqueueService(
        documents=docs,
        projects=projects,
        access=DocumentAccess(documents=docs, projects=projects),
        inference_models=inference,
    )
    session = _Session()

    jobs = await service.enqueue_transcribe_part_jobs(
        session, user, project.id, document.id, part.id, execution=CLOUD_AVAILABLE
    )

    assert len(jobs) == 1
    assert jobs[0].model_id == greek.id
    assert "line_ids" not in jobs[0].payload


async def test_region_matching_default_model_coalesces_into_one_job() -> None:
    user, project, document, part = _make_context()
    greek = _model(InferenceTask.transcribe, "greek-v2")
    block_greek = Block(
        id=uuid.uuid4(), part_id=part.id, order=0, box={}, transcribe_model_id=greek.id
    )
    l1 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_greek.id, order=0, baseline={})
    l2 = Line(id=uuid.uuid4(), part_id=part.id, block_id=None, order=1, baseline={})

    docs = _DocumentRepo(document, part, blocks=[block_greek], lines=[l1, l2])
    projects = _ProjectRepo(project)
    inference = _InferenceModels(models=[greek], resolved=_binding(greek))
    service = DocumentJobEnqueueService(
        documents=docs,
        projects=projects,
        access=DocumentAccess(documents=docs, projects=projects),
        inference_models=inference,
    )

    jobs = await service.enqueue_transcribe_part_jobs(
        _Session(), user, project.id, document.id, part.id, execution=CLOUD_AVAILABLE
    )

    assert len(jobs) == 1
    assert jobs[0].model_id == greek.id
    assert "line_ids" not in jobs[0].payload


async def test_selective_line_transcribe_uses_regions_model() -> None:
    user, project, document, part = _make_context()
    syriac = _model(InferenceTask.transcribe, "syriac-v2")
    greek = _model(InferenceTask.transcribe, "greek-v2")
    block_greek = Block(
        id=uuid.uuid4(), part_id=part.id, order=0, box={}, transcribe_model_id=greek.id
    )
    l1 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_greek.id, order=0, baseline={})
    l2 = Line(id=uuid.uuid4(), part_id=part.id, block_id=None, order=1, baseline={})

    docs = _DocumentRepo(document, part, blocks=[block_greek], lines=[l1, l2])
    projects = _ProjectRepo(project)
    inference = _InferenceModels(models=[syriac, greek])
    service = DocumentJobEnqueueService(
        documents=docs,
        projects=projects,
        access=DocumentAccess(documents=docs, projects=projects),
        inference_models=inference,
    )

    job = await service.enqueue_transcribe_part(
        _Session(),
        user,
        project.id,
        document.id,
        part.id,
        execution=CLOUD_AVAILABLE,
        model_id=syriac.id,
        line_ids=[l1.id],
    )

    assert job.model_id == greek.id
    assert job.payload["line_ids"] == [str(l1.id)]


async def test_failed_execution_check_on_second_region_stages_nothing() -> None:
    user, project, document, part = _make_context()
    syriac = _model(InferenceTask.transcribe, "syriac-v2")
    greek = _model(InferenceTask.transcribe, "greek-v2")
    block_syriac = Block(
        id=uuid.uuid4(), part_id=part.id, order=0, box={}, transcribe_model_id=syriac.id
    )
    block_greek = Block(
        id=uuid.uuid4(), part_id=part.id, order=1, box={}, transcribe_model_id=greek.id
    )
    l1 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_syriac.id, order=0, baseline={})
    l2 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_greek.id, order=1, baseline={})

    docs = _DocumentRepo(document, part, blocks=[block_syriac, block_greek], lines=[l1, l2])
    projects = _ProjectRepo(project)
    inference = _InferenceModels(models=[syriac, greek])
    service = DocumentJobEnqueueService(
        documents=docs,
        projects=projects,
        access=DocumentAccess(documents=docs, projects=projects),
        inference_models=inference,
    )
    session = _Session()

    no_capacity = ExecutionRequest(preferred=ExecutionTarget.cloud, available=frozenset())
    with pytest.raises(ConflictError):
        await service.enqueue_transcribe_part_jobs(
            session, user, project.id, document.id, part.id, execution=no_capacity
        )
    assert session.added == []
    assert session.commits == 0


async def test_document_batch_transcribe_collects_split_jobs_and_keeps_skipped_non_negative() -> (
    None
):
    user, project, document, part = _make_context()
    syriac = _model(InferenceTask.transcribe, "syriac-v2")
    greek = _model(InferenceTask.transcribe, "greek-v2")
    block_syriac = Block(
        id=uuid.uuid4(), part_id=part.id, order=0, box={}, transcribe_model_id=syriac.id
    )
    block_greek = Block(
        id=uuid.uuid4(), part_id=part.id, order=1, box={}, transcribe_model_id=greek.id
    )
    l1 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_syriac.id, order=0, baseline={})
    l2 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_greek.id, order=1, baseline={})

    docs = _DocumentRepo(document, part, blocks=[block_syriac, block_greek], lines=[l1, l2])
    projects = _ProjectRepo(project)
    access = DocumentAccess(documents=docs, projects=projects)
    inference = _InferenceModels(models=[syriac, greek])
    enqueue = DocumentJobEnqueueService(
        documents=docs, projects=projects, access=access, inference_models=inference
    )

    class _BatchRepo:
        async def part_ids_to_transcribe(self, _session, _document_id, *, only_unpaired):
            return [part.id]

        async def part_ids_with_job_in_flight(self, _session, _document_id, *, job_type):
            return set()

    batch_service = DocumentBatchService(
        documents=docs,
        projects=projects,
        access=access,
        enqueue=enqueue,
        batch=_BatchRepo(),
    )
    result = await batch_service.transcribe_document(
        _Session(), user, project.id, document.id, execution=CLOUD_AVAILABLE
    )

    assert result.queued == 2
    assert result.skipped == 0
    assert {job.model_id for job in result.jobs} == {syriac.id, greek.id}


async def test_enqueue_transcribe_part_response_exposes_all_split_jobs() -> None:
    from backend.jobs.api.schemas import enqueue_transcribe_part_response_from_orm

    user, project, document, part = _make_context()
    syriac = _model(InferenceTask.transcribe, "syriac-v2")
    greek = _model(InferenceTask.transcribe, "greek-v2")
    block_syriac = Block(
        id=uuid.uuid4(), part_id=part.id, order=0, box={}, transcribe_model_id=syriac.id
    )
    block_greek = Block(
        id=uuid.uuid4(), part_id=part.id, order=1, box={}, transcribe_model_id=greek.id
    )
    l1 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_syriac.id, order=0, baseline={})
    l2 = Line(id=uuid.uuid4(), part_id=part.id, block_id=block_greek.id, order=1, baseline={})

    docs = _DocumentRepo(document, part, blocks=[block_syriac, block_greek], lines=[l1, l2])
    projects = _ProjectRepo(project)
    access = DocumentAccess(documents=docs, projects=projects)
    inference = _InferenceModels(models=[syriac, greek])
    enqueue = DocumentJobEnqueueService(
        documents=docs, projects=projects, access=access, inference_models=inference
    )

    jobs = await enqueue.enqueue_transcribe_part_jobs(
        _Session(), user, project.id, document.id, part.id, execution=CLOUD_AVAILABLE
    )
    for job in jobs:
        job.id = uuid.uuid4()
    response = enqueue_transcribe_part_response_from_orm(jobs)

    assert len(jobs) == 2
    assert response.job_id == jobs[0].id
    assert [entry.job_id for entry in response.jobs] == [job.id for job in jobs]
    assert all(entry.execution_target == ExecutionTarget.cloud for entry in response.jobs)
