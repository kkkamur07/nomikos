-- 2026-12-14: register the four BibOCR v2 (ResNet slim + center-norm) HTR models.
--
-- Keeps all v1 rows and syriac-v2 (syriac-ppocr-v1) intact so existing bindings
-- and job history are untouched. Safe to run twice.
begin;

insert into inference_models (id, name, provider, task, artifact_ref, default_params)
values
    (gen_random_uuid(), 'syriac-west-v2', 'bibocr', 'transcribe',
     'registry://west_syriac-bibocr-v2?tag=stable', '{"device": "cpu"}'),
    (gen_random_uuid(), 'greek-v2', 'bibocr', 'transcribe',
     'registry://greek-bibocr-v2?tag=stable', '{"device": "cpu"}'),
    (gen_random_uuid(), 'coptic-v2', 'bibocr', 'transcribe',
     'registry://coptic-bibocr-v2?tag=stable', '{"device": "cpu"}'),
    (gen_random_uuid(), 'armenian-v2', 'bibocr', 'transcribe',
     'registry://armenian-bibocr-v2?tag=stable', '{"device": "cpu"}')
on conflict (name) do update
set provider = excluded.provider,
    task = excluded.task,
    artifact_ref = excluded.artifact_ref,
    default_params = excluded.default_params;

commit;
