-- 2026-12-29: expose the 2026-12-29 display-order Syriac BibOCR v2 models as
-- experimental alongside the original shipped syriac-west-v2 pin.
--
-- Renames any existing east_syriac-bibocr-v2 row in place to
-- syriac-east-v2-experimental (preserving its UUID and bindings/job provenance)
-- and upserts both syriac-east-v2-experimental and syriac-west-v2-experimental.
-- Leaves syriac-west-v2 and all other active or archived rows untouched.
-- Safe to run twice.
begin;

update inference_models
set name = 'syriac-east-v2-experimental',
    artifact_ref = 'registry://east_syriac-bibocr-v2-experimental?tag=stable'
where artifact_ref = 'registry://east_syriac-bibocr-v2?tag=stable'
  and not exists (
      select 1 from inference_models where name = 'syriac-east-v2-experimental'
  );

insert into inference_models (id, name, provider, task, artifact_ref, default_params)
values
    (gen_random_uuid(), 'syriac-east-v2-experimental', 'bibocr', 'transcribe',
     'registry://east_syriac-bibocr-v2-experimental?tag=stable', '{"device": "cpu"}'),
    (gen_random_uuid(), 'syriac-west-v2-experimental', 'bibocr', 'transcribe',
     'registry://west_syriac-bibocr-v2-experimental?tag=stable', '{"device": "cpu"}')
on conflict (name) do update
set provider = excluded.provider,
    task = excluded.task,
    artifact_ref = excluded.artifact_ref,
    default_params = excluded.default_params;

commit;
