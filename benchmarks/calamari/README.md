# Calamari benchmark

Baseline for the BibOCR comparison on coptic, armenian, greek, east_syriac and
west_syriac. One model per dataset, trained from scratch on the finetuning
split (no pretrained Calamari model exists for these scripts).

## Layout

    scripts/build_dataset.py   lay out the data (reuses the kraken builder)
    scripts/train.sh           train one dataset
    scripts/predict.py         recognise the test set and score it
    scripts/show_config.py     print the effective settings of a run
    scripts/run_all.sh         all datasets in sequence
    runs/<lang>/               data/, checkpoints/, predictions/, command.txt,
                               train.log, predict.log, predictions_test.tsv,
                               metrics_test.json
    runs/run_all.log           progress and scores
    ../common/score.py         scorer shared by all frameworks

## Commands

    scripts/train.sh east_syriac 1
    .venv/bin/python scripts/predict.py east_syriac runs/east_syriac/checkpoints/best.ckpt
    scripts/run_all.sh 1       (LANGS="coptic greek" limits the datasets)

## Calamari's defaults (all kept, values in command.txt)

- Network: conv 40 3x3, pool 2x2, conv 60 3x3, pool 2x2, BiLSTM 200, dropout 0.5.
- Image: grayscale, center normaliser to height 48, contrast normalisation,
  inversion, 16 pixels of padding. Lines wider than 4096 are dropped.
- Text: bidi reordering (auto), strip, NFC, runs of whitespace become one space.
- Adam, constant learning rate 0.001, weight decay 1e-5, gradient norm clip 5,
  weight averaging (EMA) 0.99, batch 16, at most 100 epochs per stage.
- Early stopping on validation CER: 5 epochs without improvement, counted only
  once the CER is below 0.9. `--help` prints other values for some of these;
  the JSON written by the training is authoritative.
- No fixed random seed.

## Design

- `--n_augmentations 5` (the documentation's example): stage 0 trains on each
  line plus five augmented copies, stage 1 continues on the original lines.
- `checkpoints/best.ckpt` (with `best.ckpt.json`) is the model to use. Stage 1
  resets the best CER, so its first improvement replaces the stage 0 model.
  `checkpoints/checkpoint/checkpoint_<epoch>` are for resuming only.
- Syriac: training uses display order and prediction converts back to logical
  order. All references survive this round trip, so no flag is needed.
- Calamari cuts file names at the first dot, so dots inside Greek image names
  become underscores.
- Test lines without a prediction are scored as empty and listed in predict.log.
- Possible second row: `calamari-cross-fold-train` with 5 folds and voting is
  Calamari's ensemble recipe.
