"""Add the tagging vocabulary: ``project_tags``, region and line tags, inline spans.

A project keeps its own list of tag names (ADR 0015). ``kind`` separates structural
types (a region or a line is a heading, marginalia, a catchword) from text tags (a span
of characters is an abbreviation, a person, a place). ``key`` is the canonical form two
spellings share, unique per project and kind.

``blocks.tag_id`` and ``lines.tag_id`` are nullable and ``ON DELETE SET NULL``: deleting
a tag clears it from what carried it. Inline spans live as JSONB on the ground-truth
``line_transcriptions`` row they describe, because their offsets are only meaningful
against that row's text and they are always read and written with it.

Every added column is nullable without a default, so ``ADD COLUMN`` is metadata-only.
No default vocabulary is inserted here: the API seeds a project's defaults on first use.

Downgrading drops the columns and the table, and every tag with them.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "013_tags"
down_revision: str | None = "012_document_script_fonts"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "project_tags",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "project_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("key", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=64), nullable=False),
        sa.Column("color", sa.String(length=16), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_project_tags_project_id", "project_tags", ["project_id"])
    op.create_index(
        "uq_project_tags_project_kind_key",
        "project_tags",
        ["project_id", "kind", "key"],
        unique=True,
    )
    for table in ("blocks", "lines"):
        op.add_column(
            table,
            sa.Column(
                "tag_id",
                postgresql.UUID(as_uuid=True),
                sa.ForeignKey("project_tags.id", ondelete="SET NULL"),
                nullable=True,
            ),
        )
        op.create_index(f"ix_{table}_tag_id", table, ["tag_id"])
    op.add_column(
        "line_transcriptions",
        sa.Column("text_tags", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("line_transcriptions", "text_tags")
    for table in ("lines", "blocks"):
        op.drop_index(f"ix_{table}_tag_id", table_name=table)
        op.drop_column(table, "tag_id")
    op.drop_index("uq_project_tags_project_kind_key", table_name="project_tags")
    op.drop_index("ix_project_tags_project_id", table_name="project_tags")
    op.drop_table("project_tags")
