"""Enqueue ML jobs for document parts.

One responsibility: turning "segment this page" or "transcribe these lines" into a
``pending`` row an inference agent will claim. It is the only module in this context that
knows about the ML catalog, and the only one that writes ``jobs``.

Model resolution is the substance behind the small interface: an explicit ``model_id``
wins and contributes its defaults, otherwise the nearest binding (part, then document,
then project) is consulted. For segmentation *no* binding is not an error: the job goes
out with a null model and the agent's own default applies, which is why ``NotFoundError``
from the resolver is swallowed there. For transcription it is refused: the agent's
default is one script's model, and a page in any other script would run it silently.

**Execution target** is fixed here, and only here, because this is the first moment all
three inputs exist at once: the caller's account preference and the **capacity** reading
arrive as an :class:`ExecutionRequest` from the route, and **host eligibility** is only
knowable once the model has been resolved. The request is a value, not a collaborator:
capacity is read once at the top of submission and then carried down, so nothing further
along can re-decide. When no eligible host has capacity this raises instead of writing a
row: a job created for a host nobody claims from has no terminal outcome.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.exceptions import ConflictError, NotFoundError, ValidationError
from backend.document.application.document_access import DocumentAccess
from backend.document.infrastructure.document_repository import DocumentRepository
from backend.jobs.infrastructure.orm_models import Job, JobStatus, JobType
from backend.ml.application.model_hosts import eligible_targets_for_model
from backend.ml.application.model_service import InferenceModelService
from backend.ml.domain.execution import (
    ExecutionDecision,
    ExecutionRequest,
    choose_execution_target,
)
from backend.ml.infrastructure.orm_models import InferenceModel, InferenceTask
from backend.project.infrastructure.project_repository import ProjectRepository
from backend.users.infrastructure.orm_models import User

NO_TRANSCRIBE_MODEL_MESSAGE = (
    "No transcription model is bound to this project. "
    "Pick a model in the menu or bind one to the project."
)


def _decide_execution(
    execution: ExecutionRequest, model: InferenceModel | None, *, task: InferenceTask
) -> ExecutionDecision:
    return choose_execution_target(execution, eligible=eligible_targets_for_model(model, task=task))


@dataclass(frozen=True)
class _ResolvedModel:
    model: InferenceModel | None
    model_id: UUID | None
    binding_id: UUID | None
    params: dict[str, object]


class DocumentJobEnqueueService:
    def __init__(
        self,
        documents: DocumentRepository | None = None,
        projects: ProjectRepository | None = None,
        access: DocumentAccess | None = None,
        inference_models: InferenceModelService | None = None,
    ) -> None:
        self._documents = documents or DocumentRepository()
        self._projects = projects or ProjectRepository()
        self._access = access or DocumentAccess(documents=self._documents, projects=self._projects)
        self._inference_models = inference_models or InferenceModelService()

    async def enqueue_transcribe_part(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        *,
        execution: ExecutionRequest,
        model_id: UUID | None = None,
        line_ids: list[UUID] | None = None,
    ) -> Job:
        jobs = await self.enqueue_transcribe_part_jobs(
            session,
            user,
            project_id,
            document_id,
            part_id,
            execution=execution,
            model_id=model_id,
            line_ids=line_ids,
        )
        return jobs[0]

    async def enqueue_transcribe_part_jobs(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        *,
        execution: ExecutionRequest,
        model_id: UUID | None = None,
        line_ids: list[UUID] | None = None,
    ) -> list[Job]:
        """Enqueue one transcribe job per distinct effective model on this part.

        Lines inside a region (block) with ``transcribe_model_id`` set use that region's
        model; lines in regions without an override or in no region fall back to the
        explicit ``model_id`` or the nearest part/document/project binding. When every
        target line resolves to the same model (the common case), a single job is created.
        When regions specify multiple models, one line-scoped job per model is staged and
        committed atomically in one transaction.
        """
        context = await self._access.require_part(session, user, project_id, document_id, part_id)
        document, part = context.document, context.part
        lines = await self._documents.list_part_lines(session, part.id)
        if not lines:
            raise ConflictError("Cannot transcribe a document part without layout lines")
        if line_ids is not None:
            selected_ids = set(line_ids)
            known_ids = {line.id for line in lines}
            if selected_ids - known_ids:
                raise NotFoundError("Line not found")
            if not selected_ids:
                raise ValidationError("At least one line must be selected for transcription")
            lines_by_id = {line.id: line for line in lines}
            target_lines = [lines_by_id[line_id] for line_id in line_ids]
        else:
            target_lines = lines

        block_model_by_id: dict[UUID, UUID] = {}
        if any(line.block_id is not None for line in target_lines):
            blocks = await self._documents.list_part_blocks(session, part.id)
            block_model_by_id = {
                block.id: block.transcribe_model_id
                for block in blocks
                if block.transcribe_model_id is not None
            }

        raw_groups: dict[UUID | None, list[UUID]] = {}
        for line in target_lines:
            override_model_id = (
                block_model_by_id.get(line.block_id) if line.block_id is not None else None
            )
            raw_groups.setdefault(override_model_id, []).append(line.id)

        # Resolve each group's model and coalesce groups that resolve to the same model
        # (for example, a region explicitly pinned to the same model as the page default).
        coalesced: dict[UUID, tuple[_ResolvedModel, list[UUID]]] = {}
        for override_model_id, group_line_ids in raw_groups.items():
            resolved = await self._resolve_model(
                session,
                user,
                project_id,
                document_id,
                part_id,
                override_model_id if override_model_id is not None else model_id,
                InferenceTask.transcribe,
            )
            if resolved.model is None or resolved.model_id is None:
                raise ValidationError(NO_TRANSCRIBE_MODEL_MESSAGE)
            existing = coalesced.get(resolved.model_id)
            if existing is None:
                coalesced[resolved.model_id] = (resolved, list(group_line_ids))
            else:
                existing[1].extend(group_line_ids)

        # Decide execution for every group before staging any row so a capacity failure
        # on a later region's model never leaves partial jobs committed.
        planned: list[tuple[_ResolvedModel, ExecutionDecision, list[UUID]]] = []
        for resolved, group_line_ids in coalesced.values():
            decision = _decide_execution(execution, resolved.model, task=InferenceTask.transcribe)
            planned.append((resolved, decision, group_line_ids))

        single_group = len(planned) == 1
        jobs: list[Job] = []
        for resolved, decision, group_line_ids in planned:
            payload: dict[str, object] = {
                "ml_params": dict(resolved.params),
                "execution": decision.target.value,
            }
            if not single_group:
                payload["line_ids"] = [str(line_id) for line_id in group_line_ids]
            elif line_ids is not None:
                payload["line_ids"] = [str(line_id) for line_id in line_ids]
            job = Job(
                type=JobType.transcribe,
                status=JobStatus.pending,
                user_id=user.id,
                document_id=document.id,
                document_part_id=part.id,
                model_id=resolved.model_id,
                binding_id=resolved.binding_id,
                execution_target=decision.target,
                preferred_execution_target=decision.preferred,
                payload=payload,
            )
            session.add(job)
            jobs.append(job)

        await session.commit()
        for job in jobs:
            await session.refresh(job)
        return jobs

    async def enqueue_segment_part(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        *,
        execution: ExecutionRequest,
        model_id: UUID | None = None,
        ml_params: dict[str, object] | None = None,
    ) -> Job:
        context = await self._access.require_part(session, user, project_id, document_id, part_id)
        document, part = context.document, context.part
        resolved = await self._resolve_model(
            session, user, project_id, document_id, part_id, model_id, InferenceTask.segment
        )
        # Caller-supplied params override the model's defaults key by key.
        effective_params = {**resolved.params, **(ml_params or {})}
        decision = _decide_execution(execution, resolved.model, task=InferenceTask.segment)
        job = Job(
            type=JobType.segment,
            status=JobStatus.pending,
            user_id=user.id,
            document_id=document.id,
            document_part_id=part.id,
            model_id=resolved.model_id,
            binding_id=resolved.binding_id,
            execution_target=decision.target,
            preferred_execution_target=decision.preferred,
            payload={"ml_params": effective_params, "execution": decision.target.value},
        )
        session.add(job)
        await session.commit()
        await session.refresh(job)
        return job

    async def _resolve_model(
        self,
        session: AsyncSession,
        user: User,
        project_id: UUID,
        document_id: UUID,
        part_id: UUID,
        model_id: UUID | None,
        task: InferenceTask,
    ) -> _ResolvedModel:
        """The explicit model and its defaults, else the nearest binding, else none."""
        if model_id is not None:
            model = await self._inference_models.get_model_for_task(session, model_id, task)
            return _ResolvedModel(model, model_id, None, dict(model.default_params or {}))
        try:
            resolved = await self._inference_models.resolve_for_part(
                session, user, project_id, document_id, part_id, task=task
            )
        except NotFoundError:
            return _ResolvedModel(None, None, None, {})
        return _ResolvedModel(
            resolved.model,
            resolved.model.id,
            resolved.binding.id,
            dict(resolved.effective_params),
        )
