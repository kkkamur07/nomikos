"""Job API DTOs."""

from collections.abc import Sequence
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from backend.jobs.infrastructure.orm_models import Job, JobStatus, JobType
from backend.ml.domain.execution import ExecutionTarget


class EnqueueTestJobRequest(BaseModel):
    handler: str = Field(default="noop", pattern="^(noop|fail)$")


class EnqueueTestJobResponse(BaseModel):
    job_id: UUID


class EnqueueJobResponse(BaseModel):
    """A 202 from an enqueue route: the job's id, and the host it was fixed to.

    The **execution target** is decided during submission and never changes
    (ADR 0002), so it is known before this response is written. Announcing it
    here, rather than on the first status update, closes the window between the
    click and the first poll in which the interface could say nothing about
    where the job went. That window sits exactly where a researcher is looking,
    and it is where a substituted host would otherwise go unnoticed.

    The three fields are the same three every ``JobResponse`` carries, read
    from the same columns, so this response and the job's later payload cannot
    disagree.
    """

    job_id: UUID
    execution_target: ExecutionTarget
    preferred_execution_target: ExecutionTarget
    execution_target_substituted: bool


def enqueue_job_response_from_orm(job: Job) -> EnqueueJobResponse:
    """The enqueue response for a freshly written job, naming its **inference host**."""
    return EnqueueJobResponse(
        job_id=job.id,
        execution_target=job.execution_target,
        preferred_execution_target=job.preferred_execution_target,
        execution_target_substituted=job.execution_target_substituted,
    )


class EnqueueTranscribePartResponse(EnqueueJobResponse):
    """A 202 from part transcription, carrying every job enqueued for the page.

    When every target line resolves to one model, ``jobs`` has length 1 and
    matches the top-level fields. When regions declare per-region
    ``transcribe_model_id`` overrides, ``jobs`` lists one job per distinct
    effective model while the top-level fields retain the primary job for
    backward compatibility.
    """

    jobs: list[EnqueueJobResponse] = Field(default_factory=list)


def enqueue_transcribe_part_response_from_orm(
    jobs: Sequence[Job],
) -> EnqueueTranscribePartResponse:
    """Build the 202 response for one or more part-transcription jobs."""
    if not jobs:
        raise ValueError("at least one job is required")
    entries = [enqueue_job_response_from_orm(job) for job in jobs]
    primary = entries[0]
    return EnqueueTranscribePartResponse(
        job_id=primary.job_id,
        execution_target=primary.execution_target,
        preferred_execution_target=primary.preferred_execution_target,
        execution_target_substituted=primary.execution_target_substituted,
        jobs=entries,
    )


class JobResponse(BaseModel):
    id: UUID
    type: JobType
    status: JobStatus
    payload: dict
    result: dict | None
    error: str | None
    user_id: UUID | None
    document_id: UUID | None
    document_part_id: UUID | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    # The **inference host** this job runs on, and the one the account setting
    # asked for. Both are on every representation of a job, which is what makes
    # "a failed job reports which host it failed on" true without a second
    # field: the host is stated whatever the status.
    execution_target: ExecutionTarget
    preferred_execution_target: ExecutionTarget
    # The preferred host had no capacity, so the job went to the other one.
    # Announced on the job, never in a transient toast, so a researcher who
    # looks away can still read where their work went.
    execution_target_substituted: bool = False
    # Retained for clients written against the pre-execution-target API,
    # derived from the column rather than the payload so there is one source
    # of truth. ``local_only`` was never a value here.
    execution: Literal["local", "cloud"] | None = None

    model_config = {"from_attributes": True}


def job_response_from_orm(job: Job) -> JobResponse:
    """Map ORM job to API DTO, naming the **inference host** that runs it."""
    response = JobResponse.model_validate(job)
    return response.model_copy(
        update={
            "execution_target_substituted": job.execution_target_substituted,
            "execution": job.execution_target.value,
        }
    )


class JobPageResponse(BaseModel):
    items: list[JobResponse]
    next_cursor: str | None = None


class ClearJobHistoryResponse(BaseModel):
    deleted: int
