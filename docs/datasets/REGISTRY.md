# Nomikos / BibOCR Dataset Registry & Rights Matrix

Canonical single source of truth for every manuscript and corpus used across training, pretraining, fine-tuning, and evaluation in `kkkamur07/nomikos`, including exact line splits, Hugging Face repository links, visibility (`public` vs. `private`), holding-library rights, and required citations/attributions.

> **Strict privacy rule:** Datasets containing holding-library restricted or unverified page images are hosted strictly as **private** repositories under [`huggingface.co/nomikos-project`](https://huggingface.co/nomikos-project) and are never committed to GitHub or reproduced in paper figures.

---

## 1. Hugging Face Repository Index (`nomikos-project`)

| Repository | Type | Visibility | Contents | Rights / Scope |
|---|---|---|---|---|
| [`nomikos-project/armenian-manuscript-lines`](https://huggingface.co/datasets/nomikos-project/armenian-manuscript-lines) | Dataset | **Public** | Armenian fine-tuning splits (`UCLA MS 72`, `BnF Arm. 172`, `BnF Arm. 331`) | Public domain (UCLA) + Gallica non-profit research (*Source gallica.bnf.fr / BnF*) |
| [`nomikos-project/armenian-manuscript-htr`](https://huggingface.co/datasets/nomikos-project/armenian-manuscript-htr) | Dataset | **Public** | Armenian page/XML release | Open terms with Gallica attribution |
| [`nomikos-project/syriac-manuscript-htr`](https://huggingface.co/datasets/nomikos-project/syriac-manuscript-htr) | Dataset | **Public** | Syriac open ground-truth release | Open transcriptions (`CC BY 4.0`) |
| [`nomikos-project/greek-manuscript-htr`](https://huggingface.co/datasets/nomikos-project/greek-manuscript-htr) | Dataset | **Public** | Byzantine Greek open release (`BnF Grec 1360`) | Gallica (*Source gallica.bnf.fr / BnF*) |
| [`nomikos-project/coptic-manuscript-lines`](https://huggingface.co/datasets/nomikos-project/coptic-manuscript-lines) | Dataset | **Private** | Coptic fine-tuning splits (`Napoli I B 10`, `Borg. copt. 109`) | Holding-library image restrictions (BN Naples / BAV) |
| [`nomikos-project/coptic-manuscript-htr`](https://huggingface.co/datasets/nomikos-project/coptic-manuscript-htr) | Dataset | **Private** | Coptic page/XML archive | Holding-library image restrictions (BN Naples / BAV) |
| [`nomikos-project/east-syriac-manuscript-lines`](https://huggingface.co/datasets/nomikos-project/east-syriac-manuscript-lines) | Dataset | **Private** | East Syriac fine-tuning splits (`Vat. Borg. sir. 81 ch. 4`, `Alqosh 65`) | BAV image restrictions + HMML terms on Alqosh 65 |
| [`nomikos-project/west-syriac-manuscript-lines`](https://huggingface.co/datasets/nomikos-project/west-syriac-manuscript-lines) | Dataset | **Private** | West Syriac fine-tuning splits (`SMMJ 00036`, all 133 pages) | Transcriptions `CC BY 4.0`; page images subject to library terms |
| [`nomikos-project/west-syriac-pretraining-lines`](https://huggingface.co/datasets/nomikos-project/west-syriac-pretraining-lines) | Dataset | **Private** | West Syriac pretraining (`ÖNB Cod. Syr. 1` 2024 only) | Transcriptions `CC BY 4.0`; page images subject to library terms |
| [`nomikos-project/armenian-pretraining-lines`](https://huggingface.co/datasets/nomikos-project/armenian-pretraining-lines) | Dataset | **Private** | Armenian pretraining (`Calfa Dulaurier` only) | `Apache 2.0` + Gallica images |
| [`nomikos-project/greek-manuscript-lines`](https://huggingface.co/datasets/nomikos-project/greek-manuscript-lines) | Dataset | **Private** | Byzantine Greek fine-tuning splits (`Vat. gr. 2228`) | Transcriptions `CC BY-SA 4.0`; Vatican page images gated |
| [`nomikos-project/greek-pretraining-lines`](https://huggingface.co/datasets/nomikos-project/greek-pretraining-lines) | Dataset | **Private** | Byzantine Greek pretraining (8 public corpora) | Contains `CC BY-NC-SA` (`HPGTR`) and `CC BY-ND` (`Stephanus NT 1550`) |

### Released Model Checkpoints (`nomikos-project`)

| Model Repository | Script / Role | Architecture | Visibility |
|---|---|---|---|
| [`nomikos-project/coptic-htr-calamari`](https://huggingface.co/nomikos-project/coptic-htr-calamari) | Coptic HTR | BibOCR slim (`2.7M`, ONNX) | Public |
| [`nomikos-project/armenian-htr-calamari`](https://huggingface.co/nomikos-project/armenian-htr-calamari) | Armenian HTR | BibOCR slim (`2.7M`, ONNX) | Public |
| [`nomikos-project/greek-htr-calamari`](https://huggingface.co/nomikos-project/greek-htr-calamari) | Byzantine Greek HTR | BibOCR slim (`2.7M`, ONNX; non-commercial) | Public |
| [`nomikos-project/syriac-htr-calamari`](https://huggingface.co/nomikos-project/syriac-htr-calamari) | West Syriac HTR | BibOCR slim (`2.7M`, ONNX, display order) | Public |
| [`nomikos-project/east-syriac-htr-calamari`](https://huggingface.co/nomikos-project/east-syriac-htr-calamari) | East Syriac HTR | BibOCR slim (`2.7M`, ONNX, display order) | Public |
| [`nomikos-project/segmentation-blla`](https://huggingface.co/nomikos-project/segmentation-blla) | Line segmentation | Kraken BLLA (third-party, ONNX) | Public |
| [`nomikos-project/segmentation-ppocrv6-det`](https://huggingface.co/nomikos-project/segmentation-ppocrv6-det) | Line segmentation | PP-OCRv6 det (third-party, ONNX) | Public |

---

## 2. Dataset Split Counts (Canonical Paper Splits)

| Stage | Dataset | Train | Val | Test | Total | Mean Chars/Line |
|---|---|---:|---:|---:|---:|---:|
| Fine-tuning | Coptic | 2,281 | 281 | 233 | 2,795 | 12.2 |
| Fine-tuning | Armenian | 1,777 | 212 | 243 | 2,232 | 18.2 |
| Fine-tuning | Byzantine Greek | 8,263 | 942 | 842 | 10,047 | 75.4 |
| Fine-tuning | East Syriac | 494 | 76 | 77 | 647 | 50.8 |
| Fine-tuning | West Syriac | 14,226 | 1,719 | 1,719 | 17,664 | 17.5 |
| **Total Fine-tuning** | **5 datasets (9 manuscripts)** | **27,041** | **3,230** | **3,114** | **33,385** | — |
| Pretraining | Byzantine Greek | 10,918 | 1,386 | 1,366 | 13,670 | 40.6 |
| Pretraining | Armenian | 1,155 | 167 | 139 | 1,461 | 40.9 |
| Pretraining | West Syriac | 2,189 | 270 | 273 | 2,732 | 44.3 |
| **Total Pretraining** | **3 corpora (10 sources)** | **14,262** | **1,823** | **1,778** | **17,863** | — |

---

## 3. Manuscript & Corpus Rights Matrix

| Manuscript or Corpus | Script / Role | Lines | Train? | Images in Paper? | License / Required Attribution / Citation |
|---|---|---:|---|---|---|
| **UCLA Armenian MS 72** | Armenian (FT) | 773 | Yes | **Yes** (used in Figs. 1 & 2) | Public Domain (UCLA Library Special Collections) |
| **BnF Arm. 172 & Arm. 331** | Armenian (FT) | 1,459 | Yes (non-profit research) | **Yes** (Arm. 172 used in Fig. 1) | Gallica: *"Source gallica.bnf.fr / BnF"* |
| **BnF Grec 1360** | Byzantine Greek (earlier split) | — | Yes (non-profit research) | **Yes** (used in Fig. 1) | Gallica: *"Source gallica.bnf.fr / BnF"* |
| **UPenn LJS 380** | Byzantine Greek (PT) | 104 | Yes | Yes | Public Domain (OPenn / Penn Libraries) |
| **Stavronikita MSS 53, 79, 114** | Byzantine Greek (PT) | 2,845 | Yes | Yes (with attribution) | `CC BY 4.0` (`tsochatzidis2021`, `eparchos2020`) |
| **EPARCHOS** | Byzantine Greek (PT) | 2,272 | Yes | Yes (with attribution) | `CC BY 4.0` (`eparchos2020`, DOI `10.5281/zenodo.4095301`) |
| **Bessarion** | Byzantine Greek (PT) | 270 | Yes | Yes (with attribution) | `CC BY` / `CC BY-SA` (`sfikas2024bessarion`) |
| **Calfa Dulaurier corpus** | Armenian (PT) | 1,461 | Yes | Yes | `Apache 2.0` + Gallica images (`dulaurier`) |
| **HPGTR (Bodleian)** | Byzantine Greek (PT) | 1,694 | Non-commercial only | Non-commercial only | `CC BY-NC-SA 3.0` (`platanou2022`) |
| **Stephanus NT 1550** (*New Testament lines*) | Byzantine Greek (PT) | 1,989 | Yes | Do not share modified copies | `CC BY-ND` |
| **Vat. gr. 2228** | Byzantine Greek (FT) | 10,047 | Transcriptions yes (`CC BY-SA 4.0`) | **No** (library terms check) | E-Rhetoric (`andersen-etal-2026-manuscript`, Zenodo `CC BY-SA 4.0`) |
| **Dresden A.151** | Byzantine Greek (PT) | 1,329 | Transcriptions yes (`CC BY 4.0`) | **No** (library terms check) | Zenodo DOI `10.5281/zenodo.17909605` |
| **HTR CPGR 2023 (Pal. gr. 23)** | Byzantine Greek (PT) | 3,167 | Transcriptions yes (`CC BY 4.0`) | **No** (Vatican terms) | `guenette2024` (DOI `10.5281/zenodo.10932751`) |
| **SMMJ 00036** | West Syriac (FT, all 133 pages) | 17,664 | Transcriptions yes (`CC BY 4.0`) | **No** (library terms check) | Vienna HTR Winter School 2025 (`vienna2025gt`, DOI `10.5281/zenodo.18157525`) |
| **ÖNB Cod. Syr. 1** | West Syriac (PT) | 2,732 | Transcriptions yes (`CC BY 4.0`) | **No** (library terms check) | Vienna HTR Winter School 2024 (`vienna2024gt`, DOI `10.5281/zenodo.14714089`) |
| **Alqosh 65 (DCA 00065)** | East Syriac (FT) | 143 | Yes (research) | **No** (HMML approval conflict) | Excluded from all figures; kept private |
| **Vat. Borg. sir. 81, ch. 4** | East Syriac (FT) | 504 | Not addressed (internal research only) | **No** (Vatican copyright) | Excluded from all figures; kept private |
| **Borg. copt. 109** | Coptic (FT) | 1,016 | Not addressed (internal research only) | **No** (Vatican copyright) | Excluded from all figures; kept private |
| **Napoli I B 10** | Coptic (FT) | 1,779 | Not addressed (internal research only) | **No** (BN Naples unanswered) | Excluded from all figures; kept private |
| **Alqosh 169** | Not used | 0 | **No** | **No** | Access never granted; excluded completely |
