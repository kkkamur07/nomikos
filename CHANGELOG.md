# Changelog

All notable changes to Nomikos will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] - 2026-12-21

### Added
- **Auto-updating agent model registry and CI gate**: Added `nomikos_inference.registry.sync` and `nomikos_inference.registry.validate` so the inference model registry stays synchronized with catalog/model definitions, enforced by a CI validation step in `.github/workflows/quality.yml`.
- **Line reordering API and Transcript pane controls**: Added `PATCH /api/v1/projects/{project_id}/documents/{document_id}/parts/{part_id}/lines/reorder` and wired `useLineReorder` + `LineReorderControls` into `PageEditorTranscriptEditor` and `PageEditorPlaceholderPage` with drag-and-drop, Move Up/Down buttons, `Alt+ArrowUp`/`Alt+ArrowDown` keyboard shortcuts, and full integration with the canvas Undo/Redo stack.
- **Per-region OCR model overrides**: Added `blocks.transcribe_model_id` (Alembic migration `014_block_transcribe_model`), region-aware OCR job enqueueing/batching so segments inside a region run with that region's assigned transcription model, and a per-region transcription model selector in `PageEditorRegionPanel`.
- **Transcript pane approval workflow**: Added per-row `Approve` buttons, `Enter` / `Ctrl+Enter` / `Cmd+Enter` approval with automatic row advance, header `Approve all` action, transcription layer selector, and single-line `Run OCR` trigger directly inside the Transcript pane.

### Changed
- **Inference ONNX runtime optimization**: Centralized ONNX `SessionOptions` across `bibocr`, `blla`, `calamari`, `ppocr_det`, and `ppocr_rec` adapters, configured bounded thread pools, disabled the CPU memory arena to prevent resident memory growth, and bounded the cached ONNX session pool.
- **Archived V1 transcription models (keeping `seg-v1`)**: Archived superseded V1 transcription models from the active catalog and CLI defaults while retaining `seg-v1` for segmentation, accompanied by `docs/inference/archived-v1-models.md` and the catalog archival migration script `scripts/platform/catalog/2026-12-21_archive_v1_transcribe_models.sql`.
- **Removed bottom transcription strip**: Consolidated transcription review, layer switching, and single-line OCR controls into the side-by-side Transcript pane and removed the redundant bottom transcription strip from `PageEditorPlaceholderPage`.

### Fixed
- **Cross-platform Undo/Redo (`Ctrl+Z` / `Cmd+Z`)**: Standardized Undo/Redo keyboard shortcuts across macOS, Windows, and Linux (`Ctrl+Z`/`Cmd+Z`, `Ctrl+Shift+Z`/`Cmd+Shift+Z`, `Ctrl+Y`) and serialized undo/redo replay to prevent rapid-press races.
- **Minimal canvas jumping**: Updated `PageEditorCanvas` focus behavior to pan gently only when a selected segment is outside the visible viewport rather than recentering on every selection change.
- **Syriac RTL direction and cursor placement**: Enforced explicit `dir="rtl"`, `unicode-bidi: embed`, and right alignment for Syriac and RTL lines, inferred default RTL direction on empty rows from active Syriac HTR models, and switched empty/LTR rows to RTL immediately when Syriac characters are entered.
