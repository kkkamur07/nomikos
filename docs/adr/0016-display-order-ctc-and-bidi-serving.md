# 0016. Display-order CTC training and pure-Python UAX #9 Rule L3 bidi serving

- Status: Accepted
- Date: 2026-12-29
- Builds on: [0006](./0006-onnx-runtime-is-the-inference-runtime.md),
  [0007](./0007-serving-preprocessing-reproduces-the-training-loader.md)

## Context

BibOCR (`src/models/bibocr/`) loads line crops left-to-right as `(width, height, 1)` tensors,
downscales width by 4 through its ResNet encoder, and trains `nn.CTCLoss` monotonically left to
right along image columns. Before commit `cd6b0082`, `BibocrLineDataset._encoded_target` encoded
raw logical-order Unicode strings directly. For left-to-right scripts (Greek, Armenian, Coptic)
logical order and visual left-to-right order coincide; for right-to-left Syriac, index `0` in
logical order is the **rightmost** glyph on the page, forcing CTC to align targets backwards
across the entire image width.

Switching training to visual left-to-right ("display") order fixes CTC alignment, but creates a
cross-boundary contract between training, ONNX export, and serving:

1. **Every downstream consumer expects logical reading order.** The CLI writes PAGE XML
   `<Unicode>` and `.txt` files (`nomikos_inference/cli/transcribe.py`), the browser editor
   enforces `dir="rtl"` for Syriac (`scriptDirection.ts`), and the backend PDF and DOCX exporters
   shape and mark Syriac as RTL (`uharfbuzz` / `w:bidi` / `w:rtl`, [ADR 0009](./0009-script-aware-document-exports.md)).
   If the inference adapter emits raw display-order CTC predictions verbatim, browsers double-reverse
   the text and document exports render it backwards and mis-joined.
2. **Both ONNX exporters dropped `text_order`.** Neither `src/models/bibocr/export.py` nor
   `nomikos_inference/export/bibocr/export.py` wrote `text_order` into `bibocr-onnx-v1`
   `metadata_props`, and `nomikos_inference/architectures/bibocr/adapter.py` neither read it nor
   reordered decoded strings.
3. **Rule L3 is required for vocalized Syriac, and the wheel must stay dependency-free.**
   `python-bidi>=0.5.0` (Rust `unicode-bidi`, LGPL) sits strictly in `[dependency-groups].train`,
   never in `[project].dependencies` ([ADR 0002](./0002-inference-cli-replaces-loopback-helper.md),
   [ADR 0006](./0006-onnx-runtime-is-the-inference-runtime.md)). The inference package already
   vendors a pure-Python UAX #9 implementation at `nomikos_inference/architectures/ppocr_rec/bidi/`
   (from kraken 7.1.1, Apache-2.0), but that implementation intentionally omits **UAX #9 Rule L3**
   to match kraken verbatim. `python-bidi` *does* apply Rule L3, keeping combining marks behind
   their base character in RTL runs. Reusing `ppocr_rec.bidi.get_display_map` without Rule L3
   detaches every Syriac vowel and diacritic onto the preceding letter, raising East Syriac
   Alqosh 65 CER from `0.1373`–`0.1392` to `0.5078`.
4. **Training configuration and edge cases broke clean checkouts and Syriac punctuation.**
   Unanchored `data/` and `output/` rules in `.gitignore` silently hid `config/bibocr/data/` and
   `config/bibocr/output/`, causing Hydra composition to fail on clean checkouts;
   `src/train/bibocr.py` read `cfg.data.text_order` without a default; bidi mirroring of unmatched
   brackets on Syriac lines (e.g. `[` → `]`) introduced characters missing from logical ground
   truth and crashed strict CTC encoding with OOV errors; and `finetune`/`resume` silently ignored
   or overwrote `text_order` mismatches (while `resume` skipped `line_height` validation).

## Decision

### 1. Default `text_order="display"` in training (`src/models/bibocr/textorder.py`)

- `BibocrTrainingSettings.text_order` and all tracked Hydra data configs default to `"display"`.
- `to_display_order()` and `to_logical_order()` call `python-bidi`'s `get_display(text, base_dir=None)`.
- `BibocrLineDataset` encodes CTC loss targets via `codec.to_target_order(text)` while keeping
  logical `labels` and `texts` untouched for evaluation metrics. `CharacterCodec.decode_logits()`
  and `format_frame_distributions()` convert decoded CTC output back to logical order via
  `codec.from_target_order()`.
- Keeping `"display"` as the single global default across all scripts is safe for LTR corpora
  because `get_display(..., base_dir=None)` is a verified no-op on pure Armenian, Byzantine Greek,
  and Coptic text (see Measured below).

### 2. Training, codec, and Hydra config guards (`1ce0e620`)

- **Hydra config tracking and `.gitignore`:** Anchor `/data/` and `/output/` at repository root in
  `.gitignore` so runtime artifacts remain ignored while `config/bibocr/output/default.yaml` and
  all 11 data templates under `config/bibocr/data/{finetuning,pretraining}/*.yaml` (each declaring
  `text_order: display`) are tracked in git.
- **Config fallback:** `src/train/bibocr.py::_training_settings()` reads
  `str(cfg.data.get("text_order", "display"))` so minimal or legacy struct configs omitting
  `text_order` default safely instead of raising `ConfigAttributeError`.
- **Bidi-mirrored bracket OOV fix:** When `text_order == "display"`, `CharacterCodec.from_texts()`
  unions characters from both logical `text` and `to_display_order(text)`. Fine-tune charset
  expansion in `src/models/bibocr/trainer.py::_initial_model()` similarly unions `sample.text` and
  `codec.to_target_order(sample.text)` before computing unsupported characters. Unmatched editorial
  brackets (such as `[` mirrored to `]`) are therefore always present in the codec before strict
  CTC encoding runs.
- **Checkpoint `text_order` and `line_height` guards:**
  - On `mode="finetune"`, `_initial_model()` logs a `LOGGER.warning` whenever
    `metadata.text_order != settings.text_order` and trains with the configured `settings.text_order`
    (allowing intentional migration of pre-`cd6b0082` LTR `"logical"` checkpoints while making
    accidental Syriac flips visible).
  - On `resume` (Trainer `checkpoint-N` directory), `_initial_model()` validates
    `metadata["line_height"] == settings.line_height` (raising `ValueError` on mismatch) and logs a
    `LOGGER.warning` if `settings.text_order` disagrees with the checkpoint, keeping the checkpoint's
    `text_order` so mid-run targets remain consistent.
- **Step evaluation safety:** `src/evaluate/bibocr_steps.py` passes `strict_encoding=False` to
  `BibocrLineDataset` (matching `src/models/bibocr/evaluate.py`) so unseen test-split characters
  do not crash evaluation.

### 3. `bibocr-onnx-v1` `text_order` metadata contract (`1ce0e620`, `acab54f2`)

- Both exporters — `src/models/bibocr/export.py` and `nomikos_inference/export/bibocr/export.py`
  (with `nomikos_inference/export/bibocr/checkpoint.py`) — read, validate, and emit `"text_order"`
  (`"display"` or `"logical"`) in ONNX `metadata_props`. A `.pt` checkpoint missing `text_order`
  defaults to `"logical"`; any invalid value raises `BibocrCheckpointError`.
- `nomikos_inference/architectures/bibocr/adapter.py::_checked_bibocr_session` reads
  `metadata.get("text_order", "logical")` and returns `(session, charset, line_height, text_order)`.
  - **Backward compatibility:** Existing pre-2026-12-29 `bibocr-onnx-v1` artifacts (`greek-bibocr-v2`,
    `coptic-bibocr-v2`, `armenian-bibocr-v2`, and the original shipped `west_syriac-bibocr-v2`
    at `5bb30bae`) omit `text_order` and default to `"logical"` (no reordering).
  - **Fail closed:** Any value other than `"display"` or `"logical"` raises
    `BibocrUnavailableError`.

### 4. Pure-Python UAX #9 Rule L3 serving (`acab54f2`)

- `nomikos_inference/architectures/ppocr_rec/bidi/_resolve.py` adds `_apply_l3` and a keyword-only
  `apply_l3: bool = False` flag on `get_display_map`.
  - When `apply_l3=False` (default), `ppocr_rec` behavior is untouched, preserving 100% kraken
    7.1.1 parity.
  - When `apply_l3=True`, `_apply_l3` reverses each contiguous odd-level `NSM` (non-spacing mark)
    run together with its following same-level base character in visual order (or reverses an orphan
    leading `NSM` run in place), restoring `[base, m1, m2]` order and permuting the index map
    identically.
- `nomikos_inference/architectures/shared/bidi.py` exposes `get_display_map_l3(text, base_dir=None)`
  and `reorder_display_to_logical(text, confidences)`, permuting `character_confidences` 1:1 with
  the L3 index map.
- In `nomikos_inference/architectures/bibocr/adapter.py::_run_onnx_transcribe_many`, when
  `text_order == "display"`, `_decode_greedy` output is passed through
  `reorder_display_to_logical(text, confidences)` before `response_from_decoded`.
- No new dependency is added to `pyproject.toml`. `tests/inference/unit/test_architecture_contract.py`
  explicitly guards that neither `bidi` nor `python-bidi` enters `nomikos_inference`'s import graph.

## Measured

### LTR safety and Syriac round-trip (`python-bidi` 0.7.0, `base_dir=None`)

Tested every code point across all six LTR and combining Unicode blocks — Greek (`U+0370–U+03FF`,
`U+1F00–U+1FFF`), Coptic (`U+2C80–U+2CFF`, `U+102E0–U+102FF`), Armenian (`U+0530–U+058F`,
`U+FB13–U+FB17`), and Combining Diacritical / Half Marks (`U+0300–U+036F`, `U+FE20–U+FE2F`) — plus
all real corpus lines held in the repository:

| Corpus / Unicode set | Lines or code points checked | Altered / failed round-trip |
| --- | ---: | ---: |
| 6 LTR + combining Unicode blocks (incl. NFD, accents, punctuation, digits) | all code points | **0 altered** |
| Real Armenian corpus lines | 1,726 | **0 altered** |
| Real Byzantine Greek corpus lines | 204 | **0 altered** |
| Real Syriac corpus lines (`alquosh` 576, `chapter4` 504, `hf-release` 647 + 143) | 1,870 | **0 round-trip failures** (1,870/1,870 exact, 0 new chars) |

### UAX #9 Rule L3 parity and live ONNX verification

Evaluated on East Syriac `alqosh-65/0000.xml` (20 vocalized lines with PAGE XML ground truth,
`polygon-white` crop padding 12) using the experimental 2026-12-29
`east_syriac-bibocr-v2-experimental` ONNX artifact (`1c3f52fc`, `text_order="display"`):

| Serving decode path | Parity vs `python-bidi` | Aggregate CER | Notes |
| --- | ---: | ---: | --- |
| Raw `bibocr/adapter.py` (no bidi) | 0/20 | 0.8673 | Reversed visual-order Syriac |
| `ppocr_rec.bidi.get_display_map` (no Rule L3) | 0/20 | 0.5078 | Diacritics detach onto preceding letter (GT round-trip 0/20 exact, CER 0.4765) |
| `shared/bidi.py` `reorder_display_to_logical` (Rule L3) | **20/20** | **0.1373–0.1392** | Beats `syriac-ppocr-v1` (0.3235) on the same 20 lines; 1:1 `character_confidences` on 20/20 lines |

Additional live checks against the display-order Hugging Face `best.onnx` artifacts:

- **Combined East+West Syriac v3 (`syriac-bibocr-v3` / `syriac-v3`, `bae3c36a`, 66 classes,
  HF branch `v3`):** Pretrained from the shipped West Syriac pretrain checkpoint (`94aed8ea`,
  best epoch 40/60) and fine-tuned on combined East+West Syriac (`seed=1`). Held-out test
  splits: Combined (329 lines) CER `0.0778`, WER `0.2642`, exact `0.4863`; West Syriac
  (280 lines) CER `0.0500`, WER `0.2129`, exact `0.5286`; East Syriac (49 lines) CER `0.1238`,
  WER `0.3625`, exact `0.2449`. Verified PyTorch <-> ONNX parity across widths `1..1200`
  (`max_abs_logit_diff = 1.81e-05`, 0 NaNs) and 69/69 exact Unicode matches through
  `nomikos_inference` (`alqosh-65/0000`, `alqosh-65/0001`, `chapter4/page1`) with 1:1
  `character_confidences` alignment. Supersedes the two experimental single-stage models below,
  which were archived in [archived-experimental-models.md](../inference/archived-experimental-models.md).
- **West Syriac experimental *(archived)* (`west_syriac-bibocr-v2-experimental` /
  `syriac-west-v2-experimental`, `ad47b7ea`, 43 classes):** 10/10 exact match against both
  PyTorch `best.pt` and `python-bidi` on SMMJ 36 lines, with 1:1 `character_confidences`
  alignment. Held-out test split (280 lines, 4,184 chars, single-stage from scratch): CER
  `0.0712` (vs `0.0899` on original `syriac-west-v2` at `5bb30bae`), WER `0.2915`, exact
  `0.3893`.
- **East Syriac experimental *(archived)* (`east_syriac-bibocr-v2-experimental` /
  `syriac-east-v2-experimental`, `1c3f52fc`, 41 classes):** 20/20 exact match against PyTorch
  `best.pt` and `python-bidi`. Held-out test split (49 lines, 2,528 chars, single-stage from
  scratch): CER `0.1100`, WER `0.3528`, exact `0.2449`.
- **LTR non-regression (`greek-bibocr-v2`, `3832db8b`, missing `text_order` → `"logical"`):**
  CER `0.1320` on `bnf-grec-1360/0000.xml` (10 lines, padding 0), unchanged.

## Costs accepted

- **`base_dir=None` mixed-line caveat:** Because `base_dir=None` infers paragraph direction from
  the first strong directional character, a mixed RTL line ending with strong LTR characters (for
  example a Syriac line with a trailing Latin folio reference such as `f.12r` or a Greek gloss)
  places the LTR run first in display order; the inverse `base_dir=None` pass then detects LTR
  direction and does not round-trip the RTL word order. Lines starting with an orphan combining
  mark, explicit `LRM`/`RLM` controls, or hyphenated digit ranges (`12-34 ܕܹܝܢ`) also do not
  strictly round-trip. Training and evaluation always compare against original logical ground truth,
  never against a round-tripped copy.
- **Two bidi engines (`python-bidi` in training, pure-Python UAX #9 + L3 in serving):** Keeping
  `python-bidi` out of the shipped inference wheel requires maintaining parity between
  `src/models/bibocr/textorder.py` and `nomikos_inference/architectures/shared/bidi.py`. Parity is
  enforced directly by unit tests rather than shared code.
- **Legacy ONNX artifacts lack `text_order`:** The 2026-12-10 Greek, Coptic, Armenian, and
  original shipped West Syriac (`5bb30bae`) `bibocr-onnx-v1` graphs carry no `text_order` key and
  rely on the `"logical"` fallback until re-exported.

## How to keep it true

| Component | Contract enforced | Verification |
| --- | --- | --- |
| `src/models/bibocr/textorder.py` & `codec.py` | Display-order CTC targets, mirrored-bracket union in `from_texts` | `tests/bibocr/test_text_order.py` |
| `config/bibocr/` & `src/train/bibocr.py` | Tracked Hydra configs, `text_order: display` default & `.get()` fallback | `tests/bibocr/test_configs.py` |
| `src/models/bibocr/trainer.py` | Fine-tune charset expansion (incl. mirrored chars), `text_order` mismatch warnings, resume `line_height` check | `tests/bibocr/test_text_order.py` |
| `src/models/bibocr/export.py` & `nomikos_inference/export/bibocr/` | Both exporters validate and emit `text_order` in `bibocr-onnx-v1` | `tests/export/test_calamari_trainer_export.py`, `tests/export/test_bibocr_onnx.py` |
| `nomikos_inference/architectures/ppocr_rec/bidi/_resolve.py` & `shared/bidi.py` | Kraken parity (`apply_l3=False`) and `python-bidi` Rule L3 parity (`apply_l3=True`) with 1:1 confidence permutation | `tests/inference/unit/test_ppocr_rec_bidi.py`, `tests/inference/unit/test_bibocr_training_parity.py` |
| `nomikos_inference/architectures/bibocr/adapter.py` | Default missing `text_order` to `"logical"`, reject invalid values, reorder `"display"` via Rule L3 | `tests/inference/unit/test_bibocr_adapter.py`, `tests/inference/unit/test_architecture_contract.py` |
