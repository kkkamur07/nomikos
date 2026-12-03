from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Column, DateTime, ForeignKey, Index, String, Table, Text, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from infrastructure.db import Base

if TYPE_CHECKING:
    from backend.document.infrastructure.orm_models import Document
    from backend.ml.infrastructure.orm_models import ModelBinding
    from backend.users.infrastructure.orm_models import User

project_shared_users = Table(
    "project_shared_users",
    Base.metadata,
    Column(
        "project_id",
        UUID(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "user_id", UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    ),
)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(512))
    slug: Mapped[str] = mapped_column(String(512), unique=True, index=True)
    guidelines: Mapped[str | None] = mapped_column(Text, nullable=True)
    owner_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    owner: Mapped[User | None] = relationship("User", back_populates="owned_projects")
    shared_users: Mapped[list[User]] = relationship(
        "User",
        secondary=project_shared_users,
        back_populates="shared_projects",
    )
    documents: Mapped[list[Document]] = relationship(
        "Document", back_populates="project", cascade="all, delete-orphan"
    )
    model_bindings: Mapped[list[ModelBinding]] = relationship(
        "ModelBinding", back_populates="project"
    )


class ProjectTag(Base):
    """One name in a project's tagging vocabulary (ADR 0015).

    ``kind`` says where the tag applies: ``structure`` types a region or a line
    (heading, marginalia), ``text`` marks a span of characters inside a line's
    ground-truth text (abbreviation, person). ``key`` is the canonical form two
    spellings share ("Page Number", "page_number" and "page-number" are one tag);
    ``name`` keeps the spelling the tag was first created with, for display.
    """

    __tablename__ = "project_tags"
    __table_args__ = (
        Index("uq_project_tags_project_kind_key", "project_id", "kind", "key", unique=True),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[str] = mapped_column(String(16))
    key: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(64))
    color: Mapped[str | None] = mapped_column(String(16), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
