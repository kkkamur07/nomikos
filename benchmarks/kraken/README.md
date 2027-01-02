# kraken benchmark (PP-OCRv6 small)

Baseline for the BibOCR comparison on five line-level datasets: coptic,
armenian, greek, east_syriac, west_syriac.

## Layout

    models/kraken-ppocrv6-small/small.safetensors   pretrained weights
    scripts/build_dataset.py   lay out the data for ketos (idempotent)
    scripts/train.sh           train one dataset
    scripts/predict.py         recognise the test set and score it
    scripts/show_config.py     print the hyperparameters of a run
    scripts/launch_all.sh      five trainings in tmux session `bench`
    runs/<lang>/               data/, checkpoints/, command.txt, train.log
    runs/_smoke/               smoke test runs and zero-shot predictions
    ../common/score.py         scorer shared by all frameworks

## Commands

    .venv/bin/python scripts/build_dataset.py
    scripts/train.sh east_syriac 0
    .venv/bin/python scripts/predict.py east_syriac runs/east_syriac/checkpoints/best_<score>.safetensors
    python3 ../common/score.py runs/east_syriac/predictions_test.tsv --out metrics.json

`predict.py` writes `predictions_test.tsv` and `metrics_test.json`.

## Design

- Same architecture for all datasets. Coptic is trained from scratch (30 of
  its 38 characters are missing from the pretrained codec). The others are
  fine-tuned with `--resize union`, which adds 5 characters for Armenian.
- Training text is NFD, like the pretrained codec. The scorer converts both
  sides to NFC, so CER is comparable with BibOCR.
- All other settings are the ppocrv6 defaults: AdamW+Muon, learning rate 5e-4,
  weight decay 0.01, cosine schedule, warmup 1000 steps, 100 fixed epochs,
  batch 64, padding 16, height 96, maximum width 2560, no augmentation.
  `ketos train --help` prints the vgsl defaults instead. `command.txt` records
  the values in use.

## Checkpoints

ketos keeps the 10 best epochs as `checkpoint_<epoch>-<val accuracy>.ckpt` and
writes the best one as `best_<val accuracy>.safetensors` when training ends.
An interrupted run leaves `checkpoint_abort.ckpt` and no `best_` file.

## Memory

Every batch is padded to the maximum width. Peak memory on a 48 GB card:

| Setting | Peak |
|---|---|
| batch 64, width 2560, 32 bit (default) | out of memory |
| batch 64, width 2560, `PRECISION=bf16-mixed` | 30 GB |
| batch 32, `ACCUMULATE=2`, width 2560 | 30 GB |
| batch 64, `MAX_WIDTH=1408`, 32 bit | 32 GB |

Only Greek has lines wider than 1436 pixels after scaling. 4 of its training
lines and 1 validation line exceed 2560 and are replaced by random other lines.
`PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.8` caps a run on a shared GPU.

## Notes

- `kraken.lib.models.load_any` cannot read safetensors, so `predict.py` loads
  with `kraken.models.load_models` and wraps the model for `rpred`.
- kraken cuts file names at the first dot, so dots inside Greek image names
  become underscores in `runs/greek/data`.
- With `quit early`, `-N` is ignored. The ppocrv6 default is `quit fixed`.
