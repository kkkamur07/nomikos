"""Project tag routes (ADR 0015): the vocabulary, and the tag of a region or a line."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.document.api.documents.layout import block_response
from backend.document.api.line_responses import line_response
from backend.document.api.schemas import BlockResponse, LineResponse
from backend.project.api.tag_schemas import (
    ProjectTagCreateRequest,
    ProjectTagPatchRequest,
    ProjectTagResponse,
    TagAssignRequest,
    TagInUseConflictResponse,
)
from backend.project.application.tags import ProjectTagService, TagInUseError
from backend.users.api.dependencies import get_current_user
from backend.users.infrastructure.orm_models import User
from infrastructure.db import get_db

router = APIRouter(prefix="/projects/{project_id}", tags=["tags"])
_tags = ProjectTagService()


@router.get("/tags", response_model=list[ProjectTagResponse])
async def list_project_tags(
    project_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[ProjectTagResponse]:
    """The project's vocabulary, by kind, then age, then key. Seeds the defaults of a
    kind the project has no tag of yet."""
    tags = await _tags.list_tags(db, current_user, project_id)
    return [ProjectTagResponse.model_validate(tag) for tag in tags]


@router.post(
    "/tags",
    response_model=ProjectTagResponse,
    status_code=status.HTTP_201_CREATED,
    responses={200: {"model": ProjectTagResponse, "description": "The tag already existed"}},
)
async def create_project_tag(
    project_id: UUID,
    body: ProjectTagCreateRequest,
    response: Response,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ProjectTagResponse:
    """201 with a new tag, or 200 with the existing tag the name canonicalizes to."""
    tag, created = await _tags.create_tag(
        db, current_user, project_id, kind=body.kind, name=body.name, color=body.color
    )
    if not created:
        response.status_code = status.HTTP_200_OK
    return ProjectTagResponse.model_validate(tag)


@router.patch("/tags/{tag_id}", response_model=ProjectTagResponse)
async def patch_project_tag(
    project_id: UUID,
    tag_id: UUID,
    body: ProjectTagPatchRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ProjectTagResponse:
    tag = await _tags.update_tag(
        db, current_user, project_id, tag_id, **body.model_dump(exclude_unset=True)
    )
    return ProjectTagResponse.model_validate(tag)


@router.delete(
    "/tags/{tag_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        409: {
            "model": TagInUseConflictResponse,
            "description": "The tag is in use and cascade was not set",
        }
    },
)
async def delete_project_tag(
    project_id: UUID,
    tag_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    cascade: bool = Query(default=False),
) -> Response:
    """409 while a region, line or span uses the tag, unless ``cascade=true``.

    The 409 carries ``usage_count`` so the editor can ask "remove everywhere?" with
    the number in it, which the global conflict handler (a message alone) cannot.
    """
    try:
        await _tags.delete_tag(db, current_user, project_id, tag_id, cascade=cascade)
    except TagInUseError as conflict:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=jsonable_encoder(
                {
                    "error": {
                        "code": "TAG_IN_USE",
                        "message": str(conflict),
                        "usage_count": conflict.usage_count,
                    }
                }
            ),
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.put(
    "/documents/{document_id}/parts/{part_id}/blocks/{block_id}/tag",
    response_model=BlockResponse,
)
async def set_block_tag(
    project_id: UUID,
    document_id: UUID,
    part_id: UUID,
    block_id: UUID,
    body: TagAssignRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> BlockResponse:
    block = await _tags.set_block_tag(
        db, current_user, project_id, document_id, part_id, block_id, body.tag_id
    )
    return block_response(block)


@router.put(
    "/documents/{document_id}/parts/{part_id}/lines/{line_id}/tag",
    response_model=LineResponse,
)
async def set_line_tag(
    project_id: UUID,
    document_id: UUID,
    part_id: UUID,
    line_id: UUID,
    body: TagAssignRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> LineResponse:
    line = await _tags.set_line_tag(
        db, current_user, project_id, document_id, part_id, line_id, body.tag_id
    )
    return line_response(line)
