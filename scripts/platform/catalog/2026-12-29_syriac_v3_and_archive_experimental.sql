-- 2026-12-29: add unified combined East+West Syriac BibOCR v3 (`syriac-v3`)
-- and deprecate/archive the 2026-12-29 experimental single-stage Syriac models
-- (`syriac-west-v2-experimental`, `syriac-east-v2-experimental`).
--
-- Keeps seg-v1 (blla-segment), seg-v2 (ppocr-segment), syriac-v2
-- (syriac-ppocr-v1), syriac-west-v2 (west_syriac-bibocr-v2), syriac-v3
-- (syriac-bibocr-v3), greek-v2, coptic-v2, and armenian-v2 active.
--
-- Does NOT hard-delete the archived experimental rows so historical
-- jobs.model_id references and provenance stay intact. Instead, any remaining
-- model_bindings on the experimental rows are moved to `syriac-v3` (dropping
-- colliding bindings in the same scope first) and the experimental rows are
-- marked `"archived": true` in `default_params` so `GET /inference/models`
-- hides them and new bindings/jobs refuse them.
--
-- Safe to run twice (idempotent).
begin;

-- Ensure syriac-v3 exists and converges on its canonical name/ref/params.
update inference_models
set name = 'syriac-v3',
    provider = 'bibocr',
    task = 'transcribe',
    default_params = '{"device": "cpu"}'::jsonb
where artifact_ref = 'registry://syriac-bibocr-v3?tag=stable'
  and not exists (
      select 1 from inference_models where name = 'syriac-v3'
  );

insert into inference_models (id, name, provider, task, artifact_ref, default_params)
values
    (gen_random_uuid(), 'syriac-v3', 'bibocr', 'transcribe',
     'registry://syriac-bibocr-v3?tag=stable', '{"device": "cpu"}'::jsonb)
on conflict (name) do update
set provider = excluded.provider,
    task = excluded.task,
    artifact_ref = excluded.artifact_ref,
    default_params = (coalesce(inference_models.default_params, '{}'::jsonb) - 'archived')
                     || excluded.default_params;

-- Repoint active model_bindings from deprecated experimental Syriac models to syriac-v3.
do $$
declare
  mapping record;
  old_id uuid;
  new_id uuid;
begin
  select id into new_id from inference_models where name = 'syriac-v3';
  if new_id is not null then
    for mapping in
      select * from (values
        ('syriac-west-v2-experimental', 'registry://west_syriac-bibocr-v2-experimental?tag=stable'),
        ('syriac-east-v2-experimental', 'registry://east_syriac-bibocr-v2-experimental?tag=stable'),
        ('syriac-east-v2', 'registry://east_syriac-bibocr-v2?tag=stable')
      ) as t(old_name, old_ref)
    loop
      for old_id in
        select id from inference_models
        where name = mapping.old_name or artifact_ref = mapping.old_ref
      loop
        -- Delete any deprecated binding whose scope already has a binding on syriac-v3.
        delete from model_bindings old_b
        where old_b.model_id = old_id
          and exists (
            select 1 from model_bindings new_b
            where new_b.model_id = new_id
              and new_b.task = old_b.task
              and new_b.project_id is not distinct from old_b.project_id
              and new_b.document_id is not distinct from old_b.document_id
              and new_b.document_part_id is not distinct from old_b.document_part_id
          );

        update model_bindings
        set model_id = new_id
        where model_id = old_id;

        -- Repoint any per-region block transcription overrides to syriac-v3 so
        -- transcribing those regions does not fail on the archived model guard.
        if exists (
          select 1 from information_schema.columns
          where table_schema = current_schema()
            and table_name = 'blocks'
            and column_name = 'transcribe_model_id'
        ) then
          update blocks
          set transcribe_model_id = new_id
          where transcribe_model_id = old_id;
        end if;
      end loop;
    end loop;
  end if;
end
$$;

-- Deactivate (archive) deprecated experimental Syriac rows without deleting.
update inference_models
set default_params = coalesce(default_params, '{}'::jsonb) || '{"archived": true}'::jsonb
where name in (
        'syriac-west-v2-experimental', 'west_syriac-bibocr-v2-experimental',
        'syriac-east-v2-experimental', 'east_syriac-bibocr-v2-experimental',
        'syriac-east-v2', 'east_syriac-bibocr-v2'
      )
   or artifact_ref in (
        'registry://west_syriac-bibocr-v2-experimental?tag=stable',
        'registry://east_syriac-bibocr-v2-experimental?tag=stable',
        'registry://east_syriac-bibocr-v2?tag=stable'
      );

-- Ensure seg-v1, seg-v2, and all active transcription models remain active.
update inference_models
set default_params = coalesce(default_params, '{}'::jsonb) - 'archived'
where name in (
        'seg-v1', 'seg-v2',
        'syriac-v2', 'syriac-west-v2', 'syriac-v3',
        'greek-v2', 'coptic-v2', 'armenian-v2'
      );

select name, task, artifact_ref, coalesce((default_params->>'archived')::boolean, false) as archived
from inference_models
order by archived, task, name;

commit;
