-- Equivalent of alembic revision 013_tags, for production, which never runs alembic
-- automatically. Apply once, before deploying the API build that reads the columns
-- (the ORM selects blocks.tag_id, lines.tag_id and line_transcriptions.text_tags
-- whenever it loads a page). Re-runnable: every statement checks before it acts.
--
-- The added columns are nullable without a default, so no table is rewritten.
-- No vocabulary is inserted: the API seeds a project's default tags on first use.

BEGIN;

CREATE TABLE IF NOT EXISTS project_tags (
  id uuid PRIMARY KEY,
  project_id uuid NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  kind varchar(16) NOT NULL,
  key varchar(64) NOT NULL,
  name varchar(64) NOT NULL,
  color varchar(16),
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_project_tags_project_id ON project_tags (project_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_project_tags_project_kind_key
  ON project_tags (project_id, kind, key);

ALTER TABLE blocks ADD COLUMN IF NOT EXISTS tag_id uuid
  REFERENCES project_tags(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS ix_blocks_tag_id ON blocks (tag_id);

ALTER TABLE lines ADD COLUMN IF NOT EXISTS tag_id uuid
  REFERENCES project_tags(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS ix_lines_tag_id ON lines (tag_id);

ALTER TABLE line_transcriptions ADD COLUMN IF NOT EXISTS text_tags jsonb;

-- Keep alembic's bookkeeping in step, so a later `alembic upgrade head` does not
-- create the table a second time. Skipped without an alembic_version table,
-- and a no-op unless the database was at 012_document_script_fonts before the
-- statements above.
DO $$
BEGIN
  IF to_regclass('alembic_version') IS NOT NULL THEN
    UPDATE alembic_version SET version_num = '013_tags'
    WHERE version_num = '012_document_script_fonts';
  END IF;
END
$$;

COMMIT;
