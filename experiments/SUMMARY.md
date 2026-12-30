# BibOCR Canonical Results Summary (`experiments/`)

Master index of verified test-set metrics corresponding to the BibOCR paper tables and figures. Machine-readable test metrics for all workstation and cloud runs are archived in [`results_snapshot.json`](results_snapshot.json) and the per-study folders under [`experiments/`](README.md).

---

## Table 5 — Systems With a Pretrained Starting Point (Test CER / Exact Match %, 1 Seed)

| System | Train Params | Infer Params | Coptic CER / ACC | Armenian CER / ACC | Byz. Greek CER / ACC | East Syriac CER / ACC | West Syriac CER / ACC | Mean CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BibOCR (base)** | 3.7M | 3.7M | 6.37 / 53.8 | 6.80† / **41.2** | **2.27†** / **31.0** | 10.88† / 26.5 | 5.16† / 53.2 | 6.30 |
| **BibOCR (slim)** | 2.7M | 2.7M | **6.12** / 52.5 | 6.47† / 40.2 | 2.53† / 24.8 | 10.76† / **28.6** | **5.02†** / **54.3** | **6.18** |
| TrOCR (base) | 334M | 334M | 6.97 / 47.9 | 8.63 / 36.1 | 42.66§ / 0.0 | **8.83** / 11.9 | 6.63 / 45.0 | 14.74 |
| PaddleOCR (PP-OCRv4 mobile) | 17.1M‡ | 5.5M | 7.25 / 45.0 | 8.10 / 36.1 | 81.56§ / 0.0 | 74.04 / 0.0 | 6.58 / 42.6 | 35.51 |
| Kraken PP-OCRv6 small (ckpt)¶ | 14.9M | 3.2M | — | **6.08** / **41.2** | 3.33 / 21.4 | 12.34 / 30.6 | 4.71* / 54.6* | — |

- `†` BibOCR pretrained on script pretraining corpus (East Syriac initialized from West Syriac display-order checkpoint).
- `§` Earlier split (pending current-split rerun).
- `*` Contaminated checkpoint (Kraken pretraining includes 147/280 SMMJ 00036 test lines verbatim).

---

## Table 6 — Pretraining-Free Comparison (From Scratch on Identical Fine-Tuning Splits)

| System | Train Params | Infer Params | Coptic CER / ACC | Armenian CER / ACC | Byz. Greek CER / ACC | East Syriac CER / ACC | West Syriac CER / ACC | Mean CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BibOCR (slim)** | 2.7M | 2.7M | **7.50** / **45.0** | **7.52** / **36.1** | **2.69** / **24.1** | **11.00** / **24.5** | **7.12** / **38.9** | **7.17** |
| Calamari 2.3 | 1.5M | 1.5M | 10.99 / 35.3 | 10.78 / 25.8 | 5.17 / 8.0 | 15.98 / 14.3 | 12.12 / 19.6 | 11.01 |
| Kraken PP-OCRv6 small (scratch)¶ | 13.5M | 3.1M | 9.32 / 37.0 | 9.61 / 23.7 | 4.42 / 12.2 | 20.45 / 4.1 | 7.53 / 37.9 | 10.27 |
| PyLaia | 4.8M | 4.8M | 20.41§ / 13.9 | 12.35§ / 22.7 | 78.44§ / 0.0 | 76.50 / 0.0 *(new)* | 8.79§ / 30.6 | 38.76§ |
| Kraken VGSL default§ | 4.0M | 4.0M | 85.60 / 0.0 | 85.42 / 0.0 | 78.72 / 0.0 | 79.17 / 0.0 | 94.10 / 0.0 | 84.60 |

---

## Table 4 — Augmentation Plan Study (BibOCR Slim, From Scratch, Seed 1)

| Plan | Coptic | Armenian | Byz. Greek | East Syriac | West Syriac |
|---|---:|---:|---:|---:|---:|
| **Tiered 2/2/1 (11 ops)** | 7.50 | **7.52** | **2.69** | **11.00** | **7.12** |
| Flat random (3 ops/copy, 15 ops) | **7.47** | 8.56 | 3.14 | 11.91 | 7.79 |
| Relative error reduction (%) | -0.5 | 12.2 | 14.6 | 7.6 | 8.6 |
| Paired bootstrap *p* (10k resamples) | 1.00 | 0.045 | <0.001 | 0.10 | 0.055 |

*Flat 2-op arm (seed 1) and multi-seed runs (seeds 2 & 3) are currently executing on GCP `bibocr-paper-exp` (4× NVIDIA A100 40GB) and will be merged here on completion.*

---

## Component Ablation Ladder (East Syriac Display Order, Slim, From Scratch)

| Configuration | Test CER (%) | Exact Match (%) |
|---|---:|---:|
| No augmentation, no center normalization | 20.85 | 8.2 |
| + Tiered augmentation, no center normalization | 13.65 | 26.5 |
| + Tiered augmentation + center normalization | **11.00** | 24.5 |

---

## Shipped Slim Model Error Analysis (§5.5, Exact Test Predictions)

| Script | Test Lines | CER (%) | Marks/Punct (%) | Diacritic-Only Sub (%) | Space (%) | Edge vs. Interior Error Rate |
|---|---:|---:|---:|---:|---:|---:|
| Coptic | 238 | 6.12 | 65.1 | 0.0 | 0.0 | **3.4×** (11.5% vs. 3.4%) |
| Armenian | 97 | 6.47 | 28.3 | 0.0 | 20.2 | **1.2×** (7.5% vs. 6.0%) |
| Byzantine Greek | 842 | 2.53 | 17.1 | 30.6 | 12.3 | **2.4×** (5.7% vs. 2.3%) |
| East Syriac | 49 | 10.76 | 72.4 | 0.0 | 4.0 | **1.8×** (18.4% vs. 10.1%) |
| West Syriac | 280 | 5.02 | 42.9 | 0.0 | 5.7 | **1.7×** (7.1% vs. 4.1%) |

---

## Directory Map (`experiments/`)

- `table3_architecture_ablation/` — Coptic encoder & center-normalization ablations (`plain_40_60/`, `calamari_64_128/`, `center_normalization/`, `resnet_variants/`, `extra_variants/`).
- `table4_augmentation_study/` — Tiered vs. flat random augmentation runs (`bibocr_slim/`, `paired_bootstrap/`, `exploratory_syriac_ablation/`, `legacy_calamari_3seed/`).
- `table5_6_framework_benchmarks/` — Shipped BibOCR slim/base runs (`bibocr_shipped/`), legacy pre-display Syriac archive (`bibocr_legacy_logical_syriac/`), and open HTR framework baselines (`open_frameworks/{calamari,kraken_ppocrv6,pylaia,paddleocr,trocr}/`).
- `east_syriac_component_ladder/` — Numbered 3-step East Syriac ablation (`01_no_aug_no_centernorm.json` → `02_tiered_aug_no_centernorm.json` → `03_tiered_aug_with_centernorm.json`).
- `results_snapshot.json` — Consolidated machine-readable JSON snapshot of all verified runs.
- Dataset provenance, Hugging Face links & holding-library rights: [`docs/datasets/REGISTRY.md`](../docs/datasets/REGISTRY.md).
