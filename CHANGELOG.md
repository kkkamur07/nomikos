# Changelog

All notable changes to Nomikos are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Unified Syriac BibOCR v3 (`syriac-bibocr-v3` / `syriac-v3`)**: Published the pretrained combined East+West Syriac display-order model (`seed=1`, initialized from shipped West Syriac pretrain checkpoint `94aed8ea`, best epoch 40/60; 66 classes; `text_order="display"`) to branch `v3` of `nomikos-project/syriac-htr-calamari` (pinned revision `bae3c36a`, SHA-256 `a2f7af8a...`). Held-out test CER: `0.0778` combined (329 lines, WER `0.2642`, exact `0.4863`), `0.0500` West Syriac (280 lines, WER `0.2129`, exact `0.5286`), and `0.1238` East Syriac (49 lines, WER `0.3625`, exact `0.2449`). Verified PyTorch <-> ONNX parity across widths `1..1200` (`max_abs_logit_diff = 1.81e-05`) and 69/69 exact Unicode serving matches on vocalized Syriac pages.

### Changed
- **Deprecated & archived experimental 2026-12-29 Syriac models**: Removed `west_syriac-bibocr-v2-experimental` (`syriac-west-v2-experimental`) and `east_syriac-bibocr-v2-experimental` (`syriac-east-v2-experimental`) from active `nomikos_inference/registry.yaml` (8 active models total, keeping `syriac-v2` and original shipped `syriac-west-v2` active alongside `syriac-v3`), enforced exclusion in `nomikos_inference.registry.validate`, documented their pins in `docs/inference/archived-experimental-models.md`, updated `scripts/platform/seed_dev_inference.py`, and added idempotent catalog migration `scripts/platform/catalog/2026-12-29_syriac_v3_and_archive_experimental.sql` (repointing bindings to `syriac-v3` and marking experimental rows `"archived": true` without deleting historical provenance).
- **Experimental 2026-12-29 display-order Syriac models alongside original `syriac-west-v2`**: Restored `west_syriac-bibocr-v2` (`syriac-west-v2`) to its original shipped v2 pin (`5bb30bae`, 65 classes, test CER `0.0899`), exposed the 2026-12-29 display-order Syriac BibOCR v2 models as `west_syriac-bibocr-v2-experimental` (`syriac-west-v2-experimental`, `ad47b7ea`) and `east_syriac-bibocr-v2-experimental` (`syriac-east-v2-experimental`, `1c3f52fc`) for 9 active models total, and added idempotent catalog migration `scripts/platform/catalog/2026-12-29_syriac_experimental_models.sql`.

---

## [0.5.3] - 2026-12-29

### Added
- **East Syriac BibOCR v2 (`east_syriac-bibocr-v2` / `syriac-east-v2`)**: Registered the 2026-12-29 single-stage display-order East Syriac recognizer (`1c3f52fc`, 41 classes, test CER `0.1100`, WER `0.3528`, exact `0.2449`, `line_crop_padding: 12`, `text_order="display"`) in `nomikos_inference/registry.yaml` and `scripts/platform/seed_dev_inference.py`.
- **Pure-Python UAX #9 Rule L3 bidi serving**: Added `_apply_l3` and keyword-only `apply_l3: bool = False` in `nomikos_inference/architectures/ppocr_rec/bidi/_resolve.py` plus `get_display_map_l3` / `reorder_display_to_logical` in `nomikos_inference/architectures/shared/bidi.py`, converting display-order BibOCR outputs back to logical reading order with 1:1 `character_confidences` permutation, 100% `python-bidi` parity on vocalized Syriac, and zero new runtime wheel dependencies.
- **Tracked Hydra BibOCR configs**: Anchored `/data/` and `/output/` in `.gitignore` and tracked `config/bibocr/output/default.yaml` alongside 11 `config/bibocr/data/{finetuning,pretraining}/*.yaml` templates (all defaulting to `text_order: display`) with composition tests in `tests/bibocr/test_configs.py`.
- **ADR 0016 & BibOCR documentation**: Documented the display-order CTC training contract, LTR safety verification, Hydra/codec/checkpoint guards, `bibocr-onnx-v1` `text_order` metadata, and Rule L3 serving in `docs/adr/0016-display-order-ctc-and-bidi-serving.md`, `src/models/bibocr/bibocr.md`, and `docs/inference/models-and-datasets.md`.

### Changed
- **Updated West Syriac BibOCR v2 pin (`west_syriac-bibocr-v2` / `syriac-west-v2`)**: Repinned to the 2026-12-29 single-stage display-order release (`ad47b7ea`, 43 classes, test CER `0.0712` down from `0.0899`, WER `0.2915`, exact `0.3893`, `text_order="display"`).
- **BibOCR ONNX metadata & adapter**: Both ONNX exporters (`src/models/bibocr/export.py`, `nomikos_inference/export/bibocr/export.py`) now validate and emit `text_order` in `bibocr-onnx-v1` `metadata_props`; `nomikos_inference/architectures/bibocr/adapter.py` reads `text_order` (defaulting missing keys to `"logical"` for backward compatibility with pre-2026-12-29 v2 artifacts, rejecting unknown values) and applies Rule L3 bidi reordering when `text_order == "display"`.

### Fixed
- **Syriac RTL CTC target alignment**: Trained and evaluated BibOCR targets in visual display order (`text_order="display"` default) so left-to-right CTC aligns monotonically with right-to-left Syriac line images while leaving pure LTR scripts (Armenian, Greek, Coptic) unchanged.
- **Bidi-mirrored bracket OOV crashes**: Unioned logical and display-ordered characters in `CharacterCodec.from_texts()` and `trainer.py` fine-tune charset expansion so unmatched brackets mirrored by UAX #9 (e.g. `[` → `]`) never fail strict CTC encoding.
- **Hydra config & checkpoint guards**: Added `cfg.data.get("text_order", "display")` fallback in `src/train/bibocr.py`, warned on `finetune`/`resume` `text_order` mismatches (preserving checkpoint `text_order` on `resume`), validated `line_height` on `resume`, and passed `strict_encoding=False` in `src/evaluate/bibocr_steps.py`.

---

## [0.5.2] - 2026-12-21

### Added
- **Auto-updating agent model registry and CI gate**: Added `nomikos_inference.registry.sync` (`GET /inference/v1/registry`, ETag caching to `~/.nomikos/registry-cache.yaml` with offline fallback) and `nomikos_inference.registry.validate`, enforced by CI in `.github/workflows/quality.yml`.
- **Line reordering API and Transcript pane controls**: Added `PATCH /api/v1/projects/{project_id}/documents/{document_id}/parts/{part_id}/lines/reorder` and wired `useLineReorder` + `LineReorderControls` into `PageEditorTranscriptEditor` and `PageEditorPlaceholderPage` with drag-and-drop grip handles (`⋮⋮`), `Alt+ArrowUp`/`Alt+ArrowDown` keyboard shortcuts, and full Canvas Undo/Redo integration.
- **Per-region OCR model overrides**: Added `blocks.transcribe_model_id` (Alembic migration `014_block_transcribe_model`), atomic multi-model job splitting in `DocumentJobEnqueueService` / `DocumentBatchService`, a per-region transcription model dropdown, and a one-click **Transcribe region** button in `PageEditorRegionPanel`.
- **Transcript pane approval workflow**: Added per-row `Approve` buttons, `Enter` / `Ctrl+Enter` / `Cmd+Enter` approval with automatic row advance, header `Approve all` action, transcription layer selector, and single-line `Run OCR` trigger directly inside `PageEditorTranscriptEditor`, and auto-open the Transcript pane when clicking a segment on the canvas.
- **Root `Makefile` Quick Start**: Added `make up`, `make down`, `make ps`, `make logs`, and `make test` targets with automatic local secret generation.

### Changed
- **Inference ONNX runtime optimization**: Centralized ONNX `SessionOptions` across `bibocr`, `blla`, `calamari`, `ppocr_det`, and `ppocr_rec` adapters (`NOMIKOS_ORT_THREADS`, `inter_op_num_threads=1`, `enable_cpu_mem_arena=False` by default, and a shared process-wide bounded LRU session cache via `NOMIKOS_ORT_SESSION_CACHE_SIZE`).
- **Archived V1 transcription models (keeping `seg-v1`)**: Archived superseded V1 Calamari transcription models (`greek-v1`, `armenian-v1`, `coptic-v1`, `syriac-calamari-v2`) in `docs/inference/archived-v1-models.md` and `scripts/platform/catalog/2026-12-21_archive_v1_transcribe_models.sql` while retaining `seg-v1` (`blla-segment`), `seg-v2` (`ppocr-segment`), and all V2 transcription models.
- **Removed bottom transcription strip**: Consolidated transcription review, layer switching, and single-line OCR controls into the side-by-side Transcript pane and deleted the dead bottom transcription strip modules (`PageEditorTranscriptionStrip`, `StripEditBox`, `useStripResize`, and their tests).
- **License**: Relicensed repository to `MITNC-1.0`.

### Fixed
- **Cross-platform Undo/Redo (`Ctrl+Z` / `Cmd+Z`)**: Standardized Undo/Redo shortcuts across Windows, Linux, and macOS (`Ctrl+Z`/`Cmd+Z`, `Ctrl+Shift+Z`/`Cmd+Shift+Z`, `Ctrl+Y`), added `event.code` fallback for non-Latin keyboard layouts (Greek, Syriac, Arabic, Cyrillic), guarded `AltGr`, allowed Undo/Redo to pass through `<select>`/non-text inputs, blurred external form controls on canvas interaction so `Cmd+Z`/`Ctrl+Z` immediately reaches canvas edits (including newly drawn/moved lines), and serialized canvas undo replay to prevent rapid-press races.
- **Minimal canvas jumping**: Updated `PageEditorCanvas` focus behavior (`computeGentleFocusTransform`) to pan gently only when a selected segment lies outside the visible viewport rather than recentering on every selection change.
- **Syriac RTL direction and cursor placement**: Enforced `dir="rtl"`, `unicode-bidi: embed`, and right alignment for Syriac lines, inferred default RTL direction on empty rows from active Syriac HTR models, and switched empty/LTR rows to RTL immediately when Syriac characters are entered.

---

## [0.5.1] - 2026-12-14

### Changed
- **CLI model naming**: Aligned `nomikos fetch` and `nomikos transcribe` model names with platform display names (`greek-v2`, `coptic-v2`, `armenian-v2`, `syriac-v2`, `syriac-west-v2`, `seg-v1`, `seg-v2`).

---

## [0.5.0] - 2026-12-14

### Added
- **BibOCR v2 architecture & models**: Added BibOCR v2 (ResNet slim encoder + 2-layer BiLSTM with center normalization), ONNX exporter (`bibocr-onnx-v1`), parity tests across widths `1..1200`, and registry pins for `greek-bibocr-v2`, `coptic-bibocr-v2`, `armenian-bibocr-v2`, and `west_syriac-bibocr-v2`.
- **Training pipeline**: Added BibOCR training pipeline under `training/` and updated `src/` training loop with ResNet encoder and center normalization (#199).

---

## [0.4.2] - 2026-12-04

### Added
- **Unified selection & undo model**: Single selection model across canvas and transcript, undo across canvas edits, and discoverable keyboard shortcut catalog (#192).
- **Researcher feedback round (#190, #191)**:
  - Union merge, caret line split, multi-delete with undo, and inline text tags.
  - Offline `nomikos` CLI (`nomikos fetch` / `nomikos transcribe`).
  - In-place line editing, whole-page Word (`.docx`) export, script-matching fonts, and improved transcription PDF layout/marks.
- **Documentation**: Researcher self-hosting guide (#193) and updated page editor walkthrough video (#186, #188, #197).

### Fixed
- **Canvas panning**: Restored plain drag-to-pan on the page editor canvas while keeping Shift+drag marquee selection and Space/middle-click pan over selected segments (#195).
- **Agent status banner**: Allowed dismissing the inference agent status line in every state (#194).

---

## [2026-10-12 to 2026-11-05] — Platform Correction Loop, Security & Stability

### Added
- **Correction loop (#181)**: Model output provenance tracking, multi-select segment merge, and trainable PAGE XML export.
- **October platform feedback round (#165)**: Editor polish, reading order improvements, expanded exports, admin tools, regions, feedback flow, and notification emails.
- **Health & diagnostics (#184, #187)**: Fail `/health` when the Alembic schema is behind; read the Alembic revision chain without requiring the `alembic` package in the runtime API image.

### Fixed
- **Security hardening (#189)**: Allowlisted error reasons in production, redacted logs, removed revision IDs from `/health`, and patched `next`, `pillow`, `pypdf`, `pyjwt`, and `urllib3` advisories (#167, #182, #185).
- **Quality refactor (#183)**: Consolidated backend/frontend quality round (superseding #169–#179).

---

## [2026-09-03 to 2026-09-21] — PP-OCRv6, Coptic & Character Confidences

### Added
- **PP-OCRv6 segmentation & Syriac recognition (#147, #148, #149, #151, #156)**: Added `ppocr-segment` (`seg-v2`) with full contour line polygons, `syriac-ppocr-v1` (`syriac-v2`), and user-selectable segmentation models.
- **Coptic HTR & 2-BiLSTM models (#121, #143)**: Shipped `coptic-calamari-v1` and 2-layer BiLSTM Greek, Syriac, and Armenian Calamari models, plus parity verification tooling (#153).
- **Per-character model confidences (#158)** and **per-project default models (#155, #161)**.
- **Editor & media performance (#124, #127, #134)**: Page-to-page navigation without remounting the editor, lean page turns, media egress caching, and segment health diagnostics.

### Fixed
- Kept Syriac letters joined in the character confidence view (#157), kept segment overlays crisp when zoomed (#139), and fixed paginated layout draining in the public viewer (#136).

---

## [2026-08-05 to 2026-08-29] — Nomikos Rebrand, Sharing, Public Reader & ONNX Migration

### Added
- **Project sharing & public reader (#97, #100, #102, #105)**: Email-based project sharing, secret share tokens, per-page publishing, and a read-only public document viewer.
- **Editor workflow upgrades (#84, #86, #89, #93, #98, #107)**: Drag-and-drop PDF upload, presigned direct uploads (#72), PAGE XML export with image bundle, smooth cursor-anchored zoom, canvas island, Workflow menu, and whole-chapter batch segmentation/export.
- **ONNX migration (`adr-0006-onnx-migration`)**: Standardized serving on ONNX artifacts with SHA-256 digests and Hub revision pinning, renamed project to **Nomikos** (#78), and shipped inference `0.3.0` (#82).

### Fixed
- Preserved human-edited lines when re-segmenting (#112), fixed zombie job claim race (#80), CSP for Supabase storage (#73), and canvas click-fling (#91).

---

## [inference-helper v0.1.0 – v0.1.6] - 2026-07-09 to 2026-07-21

### Added
- **Initial platform & ONNX inference helper releases**: Hugging Face Hub integration, targeted line mutations, ONNX-only inference helper with BLLA segmentation (`v0.1.5`), consolidated database migrations, and Vercel/Supabase deployment workflows.
