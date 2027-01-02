# BibOCR Canonical Results Summary (`experiments/`)

Master index of verified test-set metrics corresponding to the BibOCR paper tables and figures. Machine-readable test metrics for all workstation and cloud runs are archived in [`results_snapshot.json`](results_snapshot.json) and the per-study folders under [`experiments/`](README.md).

---

## Finalized Page-Disjoint Splits — `BibOCR (slim)` From Scratch (15/15 Complete, 3 Seeds, 150 Epochs, No Early Stopping)

*Evaluated on the finalized per-manuscript ~80/10/10 page-disjoint fine-tuning splits (`33,385` lines total across 9 manuscripts; [`docs/datasets/REGISTRY.md`](../docs/datasets/REGISTRY.md)), trained with `lr=0.001`, `epochs=150`, `early_stopping_patience=null`, seeds `1111, 1112, 1113` (`ddof=1`). Raw per-seed JSONs archived under [`clean_splits_scratch_3seed/`](clean_splits_scratch_3seed/).*

| Dataset (`Train / Val / Test`) | Seed `1111` (CER / ACC) | Seed `1112` (CER / ACC) | Seed `1113` (CER / ACC) | **Mean ± Std CER (%)** | **Mean ± Std ACC (%)** | **Mean ± Std WER (%)** |
|---|---:|---:|---:|---:|---:|---:|
| **Armenian** (`1,777 / 212 / 243`) | 7.02 / 35.8 | 7.30 / 37.0 | 7.09 / 35.8 | **7.14 ± 0.15** | **36.2 ± 0.7** | 36.97 ± 0.87 |
| **Byzantine Greek** (`8,263 / 942 / 842`) | 2.61 / 24.6 | 2.58 / 24.1 | 2.58 / 24.7 | **2.59 ± 0.02** | **24.5 ± 0.3** | 13.36 ± 0.04 |
| **Coptic** (`2,281 / 281 / 233`) | 7.80 / 48.5 | 8.26 / 47.6 | 8.88 / 43.3 | **8.31 ± 0.54** | **46.5 ± 2.8** | 54.43 ± 2.64 |
| **East Syriac** (`494 / 76 / 77`) | 7.63 / 36.4 | 7.90 / 31.2 | 7.60 / 29.9 | **7.71 ± 0.17** | **32.5 ± 3.4** | 24.48 ± 0.39 |
| **West Syriac** (`14,226 / 1,719 / 1,719`) | 6.14 / 38.5 | 6.17 / 39.5 | 6.07 / 39.2 | **6.13 ± 0.05** | **39.1 ± 0.5** | 26.93 ± 0.22 |
| **5-Dataset Macro Mean** | **6.24 / 36.8** | **6.44 / 35.9** | **6.44 / 34.6** | **6.38 ± 0.12** | **35.7 ± 1.1** | **31.23 ± 0.65** |

---

## Table 5 — Systems With a Pretrained Starting Point (Earlier Split except Byz. Greek; Test CER / Exact Match %, 1 Seed)

| System | Train Params | Infer Params | Coptic CER / ACC | Armenian CER / ACC | Byz. Greek CER / ACC | East Syriac CER / ACC | West Syriac CER / ACC | Mean CER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BibOCR (base)** | 3.7M | 3.7M | 6.37 / **53.8** | 6.80† / **41.2** | **2.27†** / **31.0** | 10.88† / 26.5 | 5.16† / 53.2 | 6.30 |
| **BibOCR (slim)** | 2.7M | 2.7M | **6.12** / 52.5 | 6.47† / 40.2 | 2.53† / 24.8 | **10.76†** / 28.6 | **5.02†** / **54.3** | **6.18** |
| TrOCR (base) | 334M | 334M | 6.97 / 47.9 | 8.63 / 36.1 | 2.93 / 21.4 | 22.11 / 6.1 | 6.63 / 45.0 | 9.45 |
| PaddleOCR (PP-OCRv4 mobile) | 17.1M‡ | 5.5M | 7.25 / 45.0 | 8.10 / 36.1 | 81.56§ / 0.0 | 74.04 / 0.0 | 6.58 / 42.6 | 35.51§ |
| Kraken PP-OCRv6 small (ckpt)¶ | 14.9M | 3.2M | — | **6.08** / **41.2** | 3.33 / 21.4 | 12.34 / **30.6** | 4.71* / 54.6* | — |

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
| PyLaia | 4.8M | 4.8M | 87.87 / 0.0 *(new)* | 12.35§ / 22.7 | 78.44§ / 0.0 | 76.50 / 0.0 *(new)* | 7.39 / 37.9 *(new)* | 52.51§ |
| Kraken VGSL default§ | 4.0M | 4.0M | 85.60 / 0.0 | 85.42 / 0.0 | 78.72 / 0.0 | 79.17 / 0.0 | 94.10 / 0.0 | 84.60 |
| PaddleOCR SVTR-Small *(in progress)* | — | — | *running* | *running* | *queued* | 13.88 / 14.3 *(new)* | 5.83 / 45.0 *(new)* | — |

---

## Table 4 — Augmentation Plan Study on Finalized Page-Disjoint Splits (BibOCR Slim, From Scratch, 150 Epochs, No Early Stopping, 3-Seed Mean ± Std)

| Plan | Armenian (3/3) | Byz. Greek | Coptic | East Syriac | West Syriac |
|---|---:|---:|---:|---:|---:|
| **Tiered 2/2/1 (11 ops)** | **7.14 ± 0.15** | **2.59 ± 0.02** *(3/3)* | **8.31 ± 0.54** *(3/3)* | **7.71 ± 0.17** *(3/3)* | **6.13 ± 0.05** *(3/3)* |
| **Flat random (3 ops/copy, 15 ops)** | 7.64 ± 0.11 *(3/3)* | *queued* | 9.04 ± 0.35 *(3/3)* | *running* | *running* |
| Relative reduction vs. 3-op (%) | **6.5%** | — | **8.1%** | — | — |
| Seed `1111` paired permutation *p* (10k) | **0.014** (`[+0.17, +1.23]` pp) | — | **0.035** (`[+0.14, +1.77]` pp) | — | — |
| 3-seed line-averaged paired perm. *p* (10k) | **0.0028** (`[+0.15, +0.82]` pp) | — | **0.0064** (`[+0.22, +1.32]` pp) | — | — |

---

## Table 4 (Earlier Split Archive) — Augmentation Plan Study (BibOCR Slim, From Scratch, 45/45 Complete, 3-Seed Mean ± Std)

| Plan | Armenian (3/3) | Byz. Greek (3/3) | Coptic (3/3) | East Syriac (3/3) | West Syriac (3/3) | 5-Script Mean |
|---|---:|---:|---:|---:|---:|---:|
| **Tiered 2/2/1 (11 ops)** | **7.56 ± 0.04** | **2.67 ± 0.03** | **7.18 ± 0.30** | **11.10 ± 0.29** | **7.19 ± 0.21** | **7.14** |
| Flat random (3 ops/copy, 15 ops) | 8.56 ± 0.33 | 3.08 ± 0.06 | 7.49 ± 0.18 | 12.03 ± 0.21 | 7.74 ± 0.06 | 7.78 |
| Flat random (2 ops/copy, 10 ops) | 8.71 ± 0.32 | 2.87 ± 0.03 | 7.44 ± 0.27 | 12.43 ± 0.54 | 7.80 ± 0.51 | 7.85 |
| Relative reduction vs. 3-op (3-seed mean, %) | 11.7 | 13.4 | 4.1 | 7.7 | 7.0 | 8.2 |
| Relative reduction vs. 2-op (3-seed mean, %) | 13.2 | 7.1 | 3.5 | 10.7 | 7.8 | 9.1 |
| Two-sided paired permutation *p* (s1, 10k) | 0.045 | <0.001 | 1.00 | 0.10 | 0.055 | — |

*All 45/45 Table 4 BibOCR slim JSONs harvested under `experiments/table4_augmentation_study/bibocr_slim/` (sample std `ddof=1`). Tiered 2/2/1 outperforms both Flat 3-op (15 ops) and Flat 2-op (10 ops) on **all 5/5 scripts** (10/10 comparisons).*

---

## Table 3 — Current-Split Coptic 3-Seed Ablation (24/24 Complete, `ddof=1`)

| Configuration | Seeds (Test CER %) | Mean ± Std CER (%) | Mean ± Std ACC (%) |
|---|---|---:|---:|
| `base` + no aug + no center norm | 7.75, 8.11, 8.32 | 8.06 ± 0.29 | 44.8 ± 1.3 |
| `base` + no aug + center norm | 8.25, 7.86, 8.14 | 8.08 ± 0.20 | 44.4 ± 0.9 |
| `base` + tiered aug + no center norm | 6.26, 6.15, 6.22 | **6.21 ± 0.05** | 52.5 ± 2.2 |
| `base` + tiered aug + center norm | 6.37, 6.15, 6.22 | 6.25 ± 0.11 | **53.2 ± 1.7** |
| `slim` + no aug + no center norm | 8.39, 9.00, 8.96 | 8.78 ± 0.34 | 44.0 ± 1.3 |
| `slim` + no aug + center norm | 8.89, 8.82, 7.86 | 8.52 ± 0.58 | 43.7 ± 2.9 |
| `slim` + tiered aug + no center norm | 6.61, 6.97, 6.72 | 6.77 ± 0.18 | 48.9 ± 2.1 |
| `slim` + tiered aug + center norm | 6.79, 6.86, 6.93 | 6.86 ± 0.07 | 48.9 ± 0.5 |

*All 24/24 runs harvested under `experiments/table3_architecture_ablation/current_coptic_3seed/`. Tiered augmentation drives a 1.66–2.01 pp (~20–23% rel.) CER drop across all 4 pairs; center normalization is statistically neutral on straight Coptic crops (in contrast to `-2.65 pp` on curved East Syriac lines below).*

---

## Combined East + West Syriac Joint Training (6-Seed `BibOCR slim`, `ddof=1`)

*Trained on pooled `data/processed/syriac_combined/finetuning` (2,568 lines: 550 vocalized East + 2,018 unvocalized West Syriac), display-order, tiered 2/2/1 aug. Pretrained runs initialize from the same 14.3k West Syriac display-order `slim` checkpoint (`slim_ep22_ckpt135630/best.pt`) as Table 5.*

| Regime / Test Split (`n`) | Seed 1 (CER / ACC) | Seed 2 (CER / ACC) | Seed 3 (CER / ACC) | Mean ± Std CER (%) | Mean ± Std ACC (%) | Dedicated Ref. (CER / ACC) |
|---|---:|---:|---:|---:|---:|---:|
| **Pretrained → East Syriac (`49`)** | 11.59 / 24.5 | 11.51 / 26.5 | 12.03 / 24.5 | 11.71 ± 0.28 | 25.2 ± 1.2 | **10.76** / **28.6** *(Table 5)* |
| **Pretrained → West Syriac (`280`)** | 5.04 / 53.2 | 4.83 / 54.6 | 4.76 / 53.6 | **4.88 ± 0.15** | 53.8 ± 0.7 | 5.02 / **54.3** *(Table 5)* |
| **Pretrained → Combined (`329`)** | 7.51 / 48.9 | 7.35 / 50.5 | 7.49 / 49.2 | **7.45 ± 0.09** | **49.5 ± 0.8** | — |
| Scratch → East Syriac (`49`) | 11.39 / 22.4 | 11.71 / 22.4 | 11.35 / 18.4 | 11.48 ± 0.20 | 21.1 ± 2.4 | **11.10 ± 0.29** / **25.2 ± 1.2** *(Table 4)* |
| Scratch → West Syriac (`280`) | 6.52 / 42.9 | 6.62 / 41.8 | 6.60 / 44.3 | **6.58 ± 0.05** | **43.0 ± 1.3** | 7.19 ± 0.21 / 38.7 ± 1.8 *(Table 4)* |
| Scratch → Combined (`329`) | 8.36 / 39.8 | 8.54 / 38.9 | 8.39 / 40.4 | 8.43 ± 0.10 | 39.7 ± 0.8 | — |

---

## Component Ablation Ladder (East Syriac Display Order, Slim, From Scratch)

| Configuration | Test CER (%) | Exact Match (%) |
|---|---:|---:|
| No augmentation, no center normalization | 20.85 | 8.2 |
| + Tiered augmentation, no center normalization | 13.65 | 26.5 |
| + Tiered augmentation + center normalization | **11.00** | 24.5 |

---

## Finalized Page-Disjoint 3-Seed Slim Error Analysis (§5.5 / Table 5, `ddof=1`)

| Script | Test Lines | CER (%) | Marks/Punct (%) | Diacritic-Only Sub (%) | Space (%) | Edge vs. Interior Error Rate |
|---|---:|---:|---:|---:|---:|---:|
| Armenian | 243 | 7.14 ± 0.15 | 33.7 ± 0.3 | 0.0 ± 0.0 | 27.6 ± 1.0 | **2.3 ± 0.1×** (13.1% vs. 5.6%) |
| Byzantine Greek | 842 | 2.59 ± 0.02 | 19.1 ± 1.4 | 30.7 ± 0.5 | 13.2 ± 0.4 | **2.4 ± 0.1×** (5.7% vs. 2.4%) |
| Coptic | 233 | 8.31 ± 0.54 | 46.9 ± 0.5 | 0.0 ± 0.0 | 1.8 ± 0.3 | **1.9 ± 0.1×** (12.1% vs. 6.5%) |
| East Syriac | 77 | 7.71 ± 0.17 | 67.5 ± 1.7 | 0.0 ± 0.0 | 7.7 ± 1.1 | **1.7 ± 0.1×** (12.3% vs. 7.3%) |
| West Syriac | 1,719 | 6.13 ± 0.05 | 60.9 ± 0.8 | 0.0 ± 0.0 | 9.0 ± 0.1 | **1.2 ± 0.0×** (7.1% vs. 5.8%) |

---

## Earlier Shipped Slim Model Error Analysis Archive (1 Seed, Pre-Rebalance Split)

| Script | Test Lines | CER (%) | Marks/Punct (%) | Diacritic-Only Sub (%) | Space (%) | Edge vs. Interior Error Rate |
|---|---:|---:|---:|---:|---:|---:|
| Coptic | 238 | 6.12 | 65.1 | 0.0 | 0.0 | **3.4×** (11.5% vs. 3.4%) |
| Armenian | 97 | 6.47 | 28.3 | 0.0 | 20.2 | **1.2×** (7.5% vs. 6.0%) |
| Byzantine Greek | 842 | 2.53 | 17.1 | 30.6 | 12.3 | **2.4×** (5.7% vs. 2.3%) |
| East Syriac | 49 | 10.76 | 72.4 | 0.0 | 4.0 | **1.8×** (18.4% vs. 10.1%) |
| West Syriac | 280 | 5.02 | 42.9 | 0.0 | 5.7 | **1.7×** (7.1% vs. 4.1%) |

---

## Directory Map (`experiments/`)

- `table3_architecture_ablation/` — Coptic encoder & center-normalization ablations (`plain_40_60/`, `calamari_64_128/`, `center_normalization/`, `resnet_variants/`, `extra_variants/`, `current_coptic_3seed/`).
- `table4_augmentation_study/` — Tiered vs. flat random augmentation runs (`bibocr_slim/`, `paired_bootstrap/`, `exploratory_syriac_ablation/`, `legacy_calamari_3seed/`).
- `table5_6_framework_benchmarks/` — Shipped BibOCR slim/base runs (`bibocr_shipped/`), legacy pre-display Syriac archive (`bibocr_legacy_logical_syriac/`), and open HTR framework baselines (`open_frameworks/{calamari,kraken_ppocrv6,pylaia,paddleocr,paddleocr_svtr_small,trocr}/`).
- `east_syriac_component_ladder/` — Numbered 3-step East Syriac ablation (`01_no_aug_no_centernorm.json` → `02_tiered_aug_no_centernorm.json` → `03_tiered_aug_with_centernorm.json`).
- `syriac_combined/` — 6-seed (3 scratch + 3 pretrained) joint East + West Syriac `BibOCR slim` evaluation splits and summaries (`summary_3seeds.json`, `summary_pretrained_3seeds.json`).
- `results_snapshot.json` — Consolidated machine-readable JSON snapshot of all verified runs.
- Dataset provenance, Hugging Face links & holding-library rights: [`docs/datasets/REGISTRY.md`](../docs/datasets/REGISTRY.md).
