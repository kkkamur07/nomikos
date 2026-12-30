# Study metrics archive

Test-set metrics for every architecture- and augmentation-study run. The corresponding
checkpoints were moved to https://huggingface.co/Pastaaaaa2003/ocr-personal-storage
(per-language folders at the repo root, with the loading code under `architecture/`) and deleted from
this repo on 2026-12-10. File naming: `<run_name>__test_metrics.json`, where the run name
encodes language, arm, stage and seed.

## Folders

1. **1_baseline/** — the stock 40/60-filter, 2×BiLSTM model (plus its bs5 / pad16 /
   naked-residual variants). This *is* the "40/60 version": the 2018 Calamari paper arm
   below uses 64/128.
2. **2_paper/** — the original Calamari-paper architecture, 64/128 filters: `paper`
   (published config, 1 LSTM, dropout 0.5), `paper_2lstm` (+ its aug / naked-res variants).
3. **3_centernorm/** — the center-normalization ablation arms: `baseline_cn`,
   `paper_2lstm_cn`, `paper_2lstm_cn_aug`, `paper_2lstm_res_cn`. Their *without*-cn
   counterparts are the same-named arms in folders 1 and 2. The ResNet with/without-cn
   comparison (`resnet60_aug` vs `resnet60_cn_aug`, etc.) is inside folder 5.
4. **4_augmentation/** — the augmentation study (armenian, coptic, greek):
   `random5`, `random5_2ops`, `easy_mild_hard` × 3 seeds, pretraining + finetuning stages.
5. **5_resnet/** — all `resnet60` / `resnet60_slim` arms across the five languages,
   including the east-syriac from-west transfers and the bs16 grid that produced the
   shipped v2 models.
6. **6_other_arms/** — height-collapse `variant` arms, `vis` and other one-offs.

All CER values are corpus-level, NFC-normalized, on the per-language held-out test split.
