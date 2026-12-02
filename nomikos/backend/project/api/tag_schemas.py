"""Request and response shapes for project tags (ADR 0015)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints, field_validator
from pydantic.json_schema import SkipJsonSchema

from backend.core.schemas.errors import ApiErrorDetail
from backend.project.application.tags import TagKind

MAX_TEXT_TAGS_PER_LINE = 500

# The display name is collapsed and checked to 64 characters by the service; the cap
# here only bounds what a request may carry before that.
TagName = Annotated[str, StringConstraints(min_length=1, max_length=256)]
TagColor = Annotated[
    str, StringConstraints(pattern=r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$", max_length=16)
]


class TextTagSpan(BaseModel):
    """One inline tag: ``length`` code points of the ground-truth text from ``offset``."""

    tag_id: UUID
    offset: int = Field(ge=0)
    length: int = Field(ge=1)


class ProjectTagResponse(BaseModel):
    id: UUID
    project_id: UUID
    kind: TagKind
    key: str
    name: str
    color: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ProjectTagCreateRequest(BaseModel):
    model_config = {"extra": "forbid"}

    kind: TagKind
    name: TagName
    color: TagColor | None = None


class ProjectTagPatchRequest(BaseModel):
    """Rename or recolour. ``name`` re-derives the key; an explicit null ``color`` clears it."""

    model_config = {"extra": "forbid"}

    name: TagName | SkipJsonSchema[None] = None
    color: TagColor | None = None

    @field_validator("name", mode="before")
    @classmethod
    def reject_explicit_null(cls, value: object) -> object:
        if value is None:
            raise ValueError("must not be null")
        return value


class TagAssignRequest(BaseModel):
    """Set (a structure tag id) or clear (null) the tag of a region or a line."""

    model_config = {"extra": "forbid"}

    tag_id: UUID | None


class TagInUseConflictDetail(ApiErrorDetail):
    """The 409 body of a delete without ``cascade``: how much a cascade would clear."""

    usage_count: int = Field(description="Regions, lines and spans that carry the tag")


class TagInUseConflictResponse(BaseModel):
    error: TagInUseConflictDetail
