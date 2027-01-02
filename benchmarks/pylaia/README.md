# PyLaia benchmark

Baseline for the BibOCR comparison on coptic, armenian, greek, east_syriac and
west_syriac. One model per dataset, trained from scratch on the finetuning
split with Teklia's PyLaia 1.1.2.

## Layout

    scripts/build_dataset.py   lay out the data (reuses the kraken builder)
    scripts/train.sh           create and train the model of one dataset
    scripts/predict.py         recognise the test set and score it
    scripts/show_config.py     print network, parameters and best epoch of a run
    scripts/run_all.sh         all datasets in sequence
    runs/<lang>/               data/, checkpoints/, predictions/, command.txt,
                               train.log, predict.log, predictions_test.tsv,
                               metrics_test.json
    runs/_smoke/               smoke test runs
    runs/run_all.log           progress and scores
    ../common/score.py         scorer shared by all frameworks

## Commands

    uv venv --python 3.10 .venv && VIRTUAL_ENV=$PWD/.venv uv pip install -r pyproject.toml
    scripts/train.sh east_syriac 1
    .venv/bin/python scripts/predict.py east_syriac runs/east_syriac/checkpoints/best.ckpt
    scripts/run_all.sh 1       (LANGS="coptic greek" limits the datasets)

## Settings (PyLaia's defaults except augmentation, values in command.txt)

- Network: conv 16, 16, 32, 32 (3x3, LeakyReLU, no batch norm, no dropout), pool
  2x2 after the first three, average pooling to height 16, 3 BiLSTM layers of
  256 units with dropout 0.5, dropout 0.5, linear layer.
- Image: grayscale, inverted, original size. `fixed_input_height` is 0, so
  lines are not rescaled and the adaptive pooling (`avgpool-16`) absorbs the
  different heights. Batches are padded to their largest image.
- RMSProp, constant learning rate 0.0005, no momentum, no weight decay, no
  gradient clipping, no scheduler, batch 8, 32 bit.
- Early stopping on validation CER: 20 epochs without improvement. PyLaia sets
  no epoch limit; Lightning's own limit of 1000 epochs then applies.
- Seed 74565. Greedy CTC decoding, no language model.

Set by us: `--train.augment_training true` (the default is off). It applies
PyLaia's `RandomBetaAffine`, a random affine distortion, to the training images
as they are loaded; there are no extra copies. Validation and test images are
not changed. Also set: `--trainer.gpus 1` (the default is the CPU), the paths, and the
logging and progress bar options, which only affect the log.

## Parameters

The size depends on the symbol table (513 parameters per output).

| Dataset | Outputs, with `<ctc>` | Parameters |
|---|---|---|
| coptic | 39 | 4,767,255 |
| armenian | 73 | 4,784,697 |
| greek | 156 | 4,827,276 |
| east_syriac | 40 | 4,767,768 |
| west_syriac | 43 | 4,769,307 |

## Design

- One symbol per code point of the NFC text, so combining marks are symbols of
  their own. The space is `<space>`.
- The symbol table holds the training and validation symbols, because PyLaia
  needs an entry for every label it reads. Symbols found only in the test set
  cannot be predicted: `-` in east_syriac, `+` and `6` in west_syriac.
- Syriac: the text is put in display order with python-bidi before training and
  predictions are put back in logical order before scoring. The same call runs
  for all datasets and leaves the left-to-right ones unchanged. All test
  references survive the round trip. PyLaia 1.1.2 has an option for this
  (`--data.reading_order RTL`); it stays at its default, LTR, since the
  tables are reordered already. Using both would undo the reordering.
- The CER in train.log and metrics.csv is the mean over validation batches; the
  test CER comes from the shared scorer.
- `checkpoints/best.ckpt` links to the epoch with the lowest validation CER.
  PyLaia keeps the best 3 and the last one in `checkpoints/experiment/`.
- Test lines without a prediction are scored as empty and listed in predict.log.

## Notes

- Environment: PyLaia 1.1.2 needs Python 3.9 or 3.10 and torch 1.13. `setuptools`
  is kept below 81 (torchmetrics imports `pkg_resources`) and `pip` is installed
  because PyLaia calls `pip freeze` at start.
- `PYTHONUTF8=1` is set because PyLaia opens its files with the locale encoding.
- PyLaia starts one data loader worker per CPU core (64 here).
