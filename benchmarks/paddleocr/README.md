# PaddleOCR benchmark (SVTR-Small)

Baseline for the BibOCR comparison on coptic, armenian, greek, east_syriac and
west_syriac. One SVTR-Small (ViT and CTC) per dataset, trained from scratch on
the finetuning split.

## Layout

    PaddleOCR/                 upstream clone, tag v3.8.0 (not in git)
    scripts/build_dataset.py   lay out the data (reuses the kraken builder)
    scripts/make_config.py     write the training config of one dataset
    scripts/train.sh           train one dataset
    scripts/predict.py         recognise the test set and score it
    scripts/show_config.py     print the network size and the outcome of a run
    scripts/run_all.sh         all datasets in sequence
    runs/<lang>/               data/, checkpoints/, predictions/, config.yml,
                               command.txt, train.log, predict.log,
                               predictions_test.tsv, metrics_test.json
    runs/_smoke/               smoke test
    runs/run_all.log           progress and scores
    ../common/score.py         scorer shared by all frameworks

## Commands

    uv sync --no-install-project
    git clone --depth 1 --branch v3.8.0 https://github.com/PaddlePaddle/PaddleOCR
    scripts/train.sh east_syriac 0
    .venv/bin/python scripts/predict.py east_syriac runs/east_syriac/checkpoints/best_accuracy
    scripts/run_all.sh 0       (LANGS="coptic greek" limits the datasets)

paddlepaddle-gpu 3.3.1 (CUDA 12.6 build), paddleocr 3.8.0, Python 3.11.

## Network

v3.8.0 has `configs/rec/rec_svtrnet.yml` for SVTR-Tiny only. The Small values
are those of `rec_svtr_small_8local_7global_stn_en.yml`, which PaddleOCR ships
in `rec_svtr_small_none_ctc_en_train.tar` with its pretrained weights:
embed_dim 96, 192, 256; depth 3, 6, 6; heads 3, 6, 8; 8 local and 7 global
mixing blocks; 192 output channels; STN rectification; CTC head.
10,389,840 parameters with the 40 classes of East Syriac (rectification
1.86 M, backbone 8.52 M, head 7.7 k). The other datasets differ slightly
through the position embedding and the number of classes, see command.txt.

`PP-OCRv6_small_rec.yml` is also called small, but is another network
(PPLCNetV4 backbone). The kraken benchmark covers PP-OCRv6 small.

## PaddleOCR's defaults (kept, from rec_svtrnet.yml)

- AdamW, beta 0.9 and 0.99, weight decay 0.05 (not on norms, position embedding
  and one-dimensional parameters), learning rate 5e-4, cosine schedule, warmup
  over the first tenth of the epochs, last incomplete batch dropped, seed 1024,
  32 bit.
- Augmentation is on. SVTRRecAug type 0: geometry (rotation, affine up to 45
  degrees, perspective) with probability 0.5, noise and blur 0.25, colour jitter
  0.25.
- Every line is stretched to one fixed size (`padding: False`), height 64. The
  STN samples it at height 32. One output step is 8 pixels at height 64.
- `best_accuracy` is the validation with the highest share of exactly correct
  lines, spaces ignored. On a tie the later one wins.

## Changed for the data

| Dataset | Train lines | Aspect ratio p95 (max) | Width at height 64 | Output steps | max_text_length | Batch | Epochs |
|---|---|---|---|---|---|---|---|
| east_syriac | 550 | 12.64 (14.31) | 816 | 102 | 69 | 128 | 2500 |
| west_syriac | 2018 | 7.39 (10.62) | 480 | 60 | 38 | 256 | 1429 |
| coptic | 2344 | 5.46 (7.76) | 352 | 44 | 25 | 512 | 2500 |
| armenian | 1087 | 9.35 (10.22) | 608 | 76 | 40 | 256 | 2500 |
| greek | 8263 | 21.46 (29.10) | 1376 | 172 | 102 | 64 | 78 |

- Epochs: the default 20 epochs are made for millions of synthetic images. Here
  they would be 80 steps for east_syriac, coptic and armenian, 140 for
  west_syriac and 2580 for greek. The smoke test (east_syriac, batch 32, 60
  epochs, 1020 steps) reached 76.42 percent CER and was still improving. Every
  dataset therefore trains for at least 10,000 steps. This number is a judgement,
  not a tuned value. The warmup stays a tenth of the epochs.
- The datasets run one after the other. Peak memory reserved is 20 to 27 GB per
  run, so two do not fit into the 35 GB that are free on GPU 0.
- Validation about every 100 steps instead of every 2000.
- Batch: 512 halved until the training fits into 27 GB, the free part of the
  shared GPU 0. The limit is enforced (`GPU_MEM_MB`). The learning rate is not
  scaled. PaddleOCR's documentation says that 5e-4 belongs to 4 GPUs with 512
  each and should follow the total batch size.
- Width: 95th percentile of the training aspect ratios, rounded up to a multiple
  of 16 (default 256). `tps_outputsize` and `img_size` are half of height and
  width, `out_char_num` is the number of output steps, as in the default.
- Dictionary: code points of the NFC training and validation text, plus space.
- `SimpleDataSet` instead of LMDB. Only the best, the latest and the last epoch
  are saved.

`command.txt` lists every changed value and the whole config.

## Text order

PaddleOCR has no bidi handling. `build_dataset.py` turns the NFC labels into
display order with `bidi.algorithm.get_display` and `predict.py` applies the
same function to the output. Left-to-right lines are not changed. One line each
of east_syriac and west_syriac does not survive the round trip. Scoring always
uses the original reference.
