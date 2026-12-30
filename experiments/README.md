# BibOCR Experiments & Benchmark Archive (`experiments/`)

Canonical home for all test-set evaluation results, ablation studies, statistical significance tests, and open-framework benchmarks reported in the BibOCR paper.

- **Human-readable paper tables & analysis:** [`SUMMARY.md`](SUMMARY.md)
- **Consolidated machine-readable snapshot:** [`results_snapshot.json`](results_snapshot.json)
- **Dataset inventory, Hugging Face links, and holding-library rights:** [`docs/datasets/REGISTRY.md`](../docs/datasets/REGISTRY.md)

All CER values are corpus-level, Unicode NFC-normalized, and evaluated on the per-language held-out test split.

---

## Naming Convention

Every experiment result JSON follows a uniform, human-readable pattern:
- **Table 3 (`table3_architecture_ablation/`):** `<script>_<architecture>_<modifiers>.json` and `current_coptic_3seed/coptic_<base|slim>_<aug|noaug>_<cn|nocn>__seed<N>.json`
- **Table 4 (`table4_augmentation_study/bibocr_slim/`):** `<script>__<plan>__seed<N>.json` where `<plan>` is `tiered_2_2_1`, `flat_3ops`, or `flat_2ops`
- **Tables 5 & 6 (`table5_6_framework_benchmarks/`):**
  - `bibocr_shipped/`: `<script>__<slim|base>_<stage>.json`
  - `open_frameworks/<framework>/`: `<script>[_<pretrained|scratch>].json`
- **East Syriac Ladder (`east_syriac_component_ladder/`):** numbered step-by-step `01_no_aug_no_centernorm.json` → `02_tiered_aug_no_centernorm.json` → `03_tiered_aug_with_centernorm.json`
- **Combined Syriac (`syriac_combined/`):** `syriac_combined_slim_<scratch|pretrained>__seed<N>__eval_<east_syriac|west_syriac|combined>.json` + `summary[_pretrained]_3seeds.json`

---

## Directory Structure

```text
experiments/
├── README.md                                  # This index
├── SUMMARY.md                                 # Markdown mirror of Paper Tables 3–8, error analysis, compute
├── results_snapshot.json                      # Consolidated JSON of all verified runs
├── table3_architecture_ablation/              # Paper Table 3: encoder & preprocessing ablations on Coptic
│   ├── plain_40_60/                           #   Stock 40/60-filter 2x BiLSTM (+ bs5, pad16, naive residual)
│   ├── calamari_64_128/                       #   Original Calamari 64/128 architecture (1- and 2-BiLSTM)
│   ├── center_normalization/                  #   Center-normalization ablation pairs for plain & 64/128 encoders
│   ├── resnet_variants/                       #   BibOCR slim & base ResNet ablations across scripts
│   ├── extra_variants/                        #   Height-collapse and exploratory architecture checks
│   └── current_coptic_3seed/                  #   Complete 24-run 3-seed Coptic factorial grid (base/slim x aug/noaug x cn/nocn)
├── table4_augmentation_study/                 # Paper Table 4: tiered (2/2/1) vs. flat random augmentation
│   ├── bibocr_slim/                           #   Canonical Table 4 BibOCR slim runs (<script>__<plan>__seed<N>.json)
│   ├── paired_bootstrap/                      #   10,000-resample paired bootstrap & permutation tests + per-line TSVs
│   ├── exploratory_syriac_ablation/           #   Diagnostic pre-display-order & lr=1e-3 Syriac checks
│   └── legacy_calamari_3seed/                 #   Earlier 3-seed Calamari-style augmentation study
├── table5_6_framework_benchmarks/             # Paper Tables 5 & 6: pretrained & from-scratch framework benchmarks
│   ├── bibocr_shipped/                        #   Shipped Table 5 BibOCR slim (2.7M) & base (3.7M) runs
│   ├── bibocr_legacy_logical_syriac/          #   Pre-display-order logical Syriac archive (superseded)
│   └── open_frameworks/                       #   Per-framework baseline results
│       ├── calamari/                          #     Calamari 2.3 (from scratch, 5 scripts)
│       ├── kraken_ppocrv6/                    #     Kraken 7.3 PP-OCRv6 small (pretrained & from scratch)
│       ├── pylaia/                            #     PyLaia (from scratch, current splits)
│       ├── paddleocr/                         #     PaddleOCR PP-OCRv4 mobile
│       ├── paddleocr_svtr_small/              #     PaddleOCR SVTR-Small (from scratch, Appendix F)
│       └── trocr/                             #     TrOCR base (334M, canonical 5-script beam4 & greedy)
├── east_syriac_component_ladder/              # Numbered 3-step East Syriac ablation (01 -> 02 -> 03)
└── syriac_combined/                           # 6-seed (3 scratch + 3 pretrained) joint East+West Syriac BibOCR slim runs
```

---

## Checkpoints & Reproducibility

- Shipped CPU-ready ONNX checkpoints live publicly under [`huggingface.co/nomikos-project`](https://huggingface.co/nomikos-project) (see [`docs/datasets/REGISTRY.md`](../docs/datasets/REGISTRY.md)).
- Historical ablation checkpoints are archived in [`Pastaaaaa2003/ocr-personal-storage`](https://huggingface.co/Pastaaaaa2003/ocr-personal-storage).
- Reproducible Hydra configs and training launchers live in [`config/bibocr/`](../config/bibocr/) and [`scripts/bibocr/`](../scripts/bibocr/).
