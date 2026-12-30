# BibOCR Experiments & Benchmark Archive (`experiments/`)

Canonical home for all test-set evaluation results, ablation studies, statistical significance tests, and open-framework benchmarks reported in the BibOCR paper.

- **Human-readable paper tables & analysis:** [`SUMMARY.md`](SUMMARY.md)
- **Consolidated machine-readable snapshot:** [`results_snapshot.json`](results_snapshot.json)
- **Dataset inventory, Hugging Face links, and holding-library rights:** [`docs/datasets/REGISTRY.md`](../docs/datasets/REGISTRY.md)

All CER values are corpus-level, Unicode NFC-normalized, and evaluated on the per-language held-out test split.

---

## Directory Structure

```text
experiments/
├── README.md                                  # This index
├── SUMMARY.md                                 # Markdown mirror of Paper Tables 3–8, error analysis, compute
├── results_snapshot.json                      # Consolidated JSON of all verified test_metrics.json runs
├── table3_architecture_ablation/              # Paper Table 3: encoder & preprocessing ablations on Coptic
│   ├── plain_40_60/                           #   Stock 40/60-filter 2x BiLSTM (+ bs5, pad16, naive residual)
│   ├── calamari_64_128/                       #   Original Calamari 64/128 architecture (1- and 2-BiLSTM)
│   ├── center_normalization/                  #   Center-normalization ablation pairs for plain & 64/128 encoders
│   ├── resnet_variants/                       #   ResNet slim (40/60/80) & base (64/128/256) arms across scripts
│   └── extra_variants/                        #   Height-collapse and exploratory architecture checks
├── table4_augmentation_study/                 # Paper Table 4: tiered (2/2/1) vs. flat random augmentation
│   ├── bibocr_slim/                           #   Current BibOCR slim display-order runs (tiered, flat 3-op, flat 2-op)
│   ├── paired_bootstrap/                      #   10,000-resample paired bootstrap & permutation tests + per-line TSVs
│   └── legacy_calamari_3seed/                 #   Earlier 3-seed Calamari-style augmentation study (Armenian/Coptic/Greek)
├── table5_6_framework_benchmarks/             # Paper Tables 5 & 6: pretrained & from-scratch framework benchmarks
│   ├── bibocr_shipped_slim_base/              #   Shipped BibOCR slim (2.7M) & base (3.7M) pretrain/finetune runs
│   ├── bibocr_syriac_display_order/           #   Display-order East & West Syriac BibOCR slim/base runs
│   └── open_frameworks/                       #   Calamari 2.3, Kraken PP-OCRv6, PyLaia, PaddleOCR, TrOCR, zero-shot
└── east_syriac_component_ladder/              # Step-by-step component ablation on East Syriac (noaug/nocn -> +aug -> +cn)
```

---

## Checkpoints & Reproducibility

- Shipped CPU-ready ONNX checkpoints live publicly under [`huggingface.co/nomikos-project`](https://huggingface.co/nomikos-project) (see [`docs/datasets/REGISTRY.md`](../docs/datasets/REGISTRY.md)).
- Historical ablation checkpoints are archived in [`Pastaaaaa2003/ocr-personal-storage`](https://huggingface.co/Pastaaaaa2003/ocr-personal-storage).
- Reproducible Hydra configs and training launchers live in [`config/bibocr/`](../config/bibocr/) and [`scripts/bibocr/`](../scripts/bibocr/).
