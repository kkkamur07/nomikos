-- 2026-12-29: register the East Syriac BibOCR v2 (display-order CTC) HTR model.
--
-- Keeps all existing active V2 and archived V1 rows untouched. Safe to run twice.
begin;

insert into inference_models (id, name, provider, task, artifact_ref, default_params)
values
    (gen_random_uuid(), 'syriac-east-v2', 'bibocr', 'transcribe',
     'registry://east_syriac-bibocr-v2?tag=stable', '{"device": "cpu"}')
on conflict (name) do update
set provider = excluded.provider,
    task = excluded.task,
    artifact_ref = excluded.artifact_ref,
    default_params = excluded.default_params;

commit;
