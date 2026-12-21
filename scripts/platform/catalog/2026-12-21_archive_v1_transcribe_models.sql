-- 2026-12-21: deactivate retired V1 Calamari transcription models.
--
-- Keeps seg-v1 (blla-segment), seg-v2 (ppocr-segment), and all V2 transcription
-- models (syriac-v2, syriac-west-v2, greek-v2, coptic-v2, armenian-v2) active.
--
-- Does NOT hard-delete the V1 rows so historical jobs.model_id references and
-- provenance stay intact. Instead, any remaining model_bindings on V1 rows are
-- moved to their V2 replacements (dropping colliding bindings in the same scope
-- first) and the V1 rows are marked `"archived": true` in `default_params` so
-- `GET /inference/models` hides them and new bindings/jobs refuse them.
--
-- Safe to run twice (idempotent).
begin;

-- Repoint active model_bindings from retired V1 transcription models to V2.
do $$
declare
  mapping record;
  old_id uuid;
  new_id uuid;
begin
  for mapping in
    select * from (values
      ('greek-v1', 'registry://greek-calamari-v1?tag=stable', 'greek-v2'),
      ('armenian-v1', 'registry://armenian-calamari-v1?tag=stable', 'armenian-v2'),
      ('coptic-v1', 'registry://coptic-calamari-v1?tag=stable', 'coptic-v2'),
      ('syriac-calamari-v2', 'registry://syriac-calamari-v2?tag=stable', 'syriac-v2')
    ) as t(old_name, old_ref, new_name)
  loop
    select id into new_id from inference_models where name = mapping.new_name;
    if new_id is null then
      continue;
    end if;

    for old_id in
      select id from inference_models
      where name = mapping.old_name or artifact_ref = mapping.old_ref
    loop
      -- Delete any V1 binding whose scope already has a binding on the V2 model.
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
    end loop;
  end loop;
end
$$;

-- Deactivate (archive) retired V1 Calamari transcription rows without deleting.
update inference_models
set default_params = coalesce(default_params, '{}'::jsonb) || '{"archived": true}'::jsonb
where name in (
        'greek-v1', 'greek-calamari-v1',
        'armenian-v1', 'armenian-calamari-v1',
        'coptic-v1', 'coptic-calamari-v1',
        'syriac-calamari-v2'
      )
   or artifact_ref in (
        'registry://greek-calamari-v1?tag=stable',
        'registry://armenian-calamari-v1?tag=stable',
        'registry://coptic-calamari-v1?tag=stable',
        'registry://syriac-calamari-v2?tag=stable'
      );

-- Ensure seg-v1, seg-v2, and all V2 transcription models remain active.
update inference_models
set default_params = coalesce(default_params, '{}'::jsonb) - 'archived'
where name in (
        'seg-v1', 'seg-v2',
        'syriac-v2', 'syriac-west-v2',
        'greek-v2', 'coptic-v2', 'armenian-v2'
      );

select name, task, artifact_ref, coalesce((default_params->>'archived')::boolean, false) as archived
from inference_models
order by archived, task, name;

commit;
