"""Add ``blocks.transcribe_model_id`` for per-region transcription model overrides.

A region (block) may optionally pin a transcription model from ``inference_models``.
Lines inside that region are transcribed with its model; lines in regions without an
override (or in no region) fall back to the page/document/project default model.

The column is nullable without a default, so ``ADD COLUMN`` is metadata-only, and
``ON DELETE SET NULL`` ensures removing a model from the catalog reverts any region
referencing it back to the default without losing the region itself.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "014_block_transcribe_model"
down_revision: str | None = "013_tags"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "blocks",
        sa.Column(
            "transcribe_model_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("inference_models.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.create_index(
        "ix_blocks_transcribe_model_id",
        "blocks",
        ["transcribe_model_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_blocks_transcribe_model_id", table_name="blocks")
    op.drop_column("blocks", "transcribe_model_id")
