# Archived Experimental Models

The two single-stage 2026-12-29 display-order Syriac BibOCR v2 experimental models (`west_syriac-bibocr-v2-experimental` / `syriac-west-v2-experimental` and `east_syriac-bibocr-v2-experimental` / `syriac-east-v2-experimental`) were deprecated and retired from active `nomikos_inference/registry.yaml` on 2026-12-29 in favor of the unified pretrained combined East+West Syriac model **`syriac-bibocr-v3`** (display name **`syriac-v3`**).

> **Note:** `syriac-ppocr-v1` (`syriac-v2`) and the original shipped `west_syriac-bibocr-v2` (`syriac-west-v2`, `5bb30bae`) remain active alongside `syriac-bibocr-v3` (`syriac-v3`). For archived Calamari V1 models, see [archived-v1-models.md](archived-v1-models.md).

This document preserves every artifact pin, preprocessing parameter, and evaluation metric for provenance and local reproduction. In production databases, these rows are deactivated (marked `"archived": true` in `inference_models.default_params`, with any active `model_bindings` repointed to `syriac-v3`) via `scripts/platform/catalog/2026-12-29_syriac_v3_and_archive_experimental.sql` rather than hard-deleted so historical `jobs` and transcription provenance remain intact.

## Summary

| Model ID | Display Name | Architecture | Line Crop (Padding) | Text Order | Test CER | Test WER | Exact Match | Codec Size | Weights Source |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `west_syriac-bibocr-v2-experimental` | `syriac-west-v2-experimental` | `bibocr` | `polygon-white` (`12` px) | `display` | `0.0712` | `0.2915` | `0.3893` | 43 chars | `hf://nomikos-project/syriac-htr-calamari@stable` |
| `east_syriac-bibocr-v2-experimental` | `syriac-east-v2-experimental` | `bibocr` | `polygon-white` (`12` px) | `display` | `0.1100` | `0.3528` | `0.2449` | 41 chars | `hf://nomikos-project/east-syriac-htr-calamari@stable` |

## Shared Architecture & Preprocessing Notes

Both models used the BibOCR v2 slim architecture (`bibocr-onnx-v1`, opset 17):
- **Topology:** ResNet slim encoder (widths 40/60/80, 2.68M parameters) + 2-layer BiLSTM (200, dropout 0.3), line height `48`, blank index `0`, center-normalized and inverted to ink-bright (`paper_value=0`, `ink=255`).
- **Training regime:** Single-stage from scratch (`seed=1`, batch size 16, tiered augmentation) with display-order CTC targets (`text_order="display"`), served with pure-Python UAX #9 Rule L3 bidi reordering (`nomikos-inference >= 0.5.3`, [ADR 0016](../adr/0016-display-order-ctc-and-bidi-serving.md)).
- **Line crop:** `polygon-white` with `line_crop_padding: 12` px.

---

## Model Details

### 1. `west_syriac-bibocr-v2-experimental` (`syriac-west-v2-experimental`)

- **Model ID:** `west_syriac-bibocr-v2-experimental`
- **Display Name:** `syriac-west-v2-experimental`
- **Task:** `transcribe`
- **Architecture:** `bibocr`
- **Device:** `cpu`
- **Host Eligibility:** `local`
- **Line Crop:** `polygon-white`
- **Line Crop Padding:** `12`
- **Weights Source:** `hf://nomikos-project/syriac-htr-calamari@stable` (HF branch `v2`)
- **Hub Revision:** `ad47b7eafcc0b44117e7016c141cc288563cebe1`
- **Artifact SHA-256 (`best.onnx`):** `51f4d1f776fa8e4a33bbd52d848931c60d8c5c2ca9eadd46b461cdd6f71176ab`
- **Test Metrics & Notes:**
  - Held-out West Syriac test split (280 lines, 4,184 chars): CER `0.0712`, WER `0.2915`, exact match `0.3893` over 43 classes.
  - Verified PyTorch <-> ONNX exact greedy match and 10/10 Rule L3 bidi parity on SMMJ 36 lines.
  - Replaced by: `syriac-bibocr-v3` (`syriac-v3`, West Syriac test CER `0.0500`, WER `0.2129`, exact `0.5286`).

### 2. `east_syriac-bibocr-v2-experimental` (`syriac-east-v2-experimental`)

- **Model ID:** `east_syriac-bibocr-v2-experimental`
- **Display Name:** `syriac-east-v2-experimental`
- **Task:** `transcribe`
- **Architecture:** `bibocr`
- **Device:** `cpu`
- **Host Eligibility:** `local`
- **Line Crop:** `polygon-white`
- **Line Crop Padding:** `12`
- **Weights Source:** `hf://nomikos-project/east-syriac-htr-calamari@stable` (HF branch `v2`)
- **Hub Revision:** `1c3f52fc2949ddfd8db08e22c4da6bf91e6e7cf2`
- **Artifact SHA-256 (`best.onnx`):** `0df6016350ef87e9b57c12a34522f75f4641f390329a1d64b3a3fb28c22aa882`
- **Test Metrics & Notes:**
  - Held-out East Syriac test split (49 lines, 2,528 chars): CER `0.1100`, WER `0.3528`, exact match `0.2449` over 41 classes.
  - Verified PyTorch <-> ONNX exact greedy match and 20/20 Rule L3 bidi parity on Alqosh 65 lines.
  - Replaced by: `syriac-bibocr-v3` (`syriac-v3`, unified combined East+West Syriac model; East Syriac test CER `0.1238`, exact `0.2449`, combined CER `0.0778`).

---

## Archived Registry YAML Snapshot

To run either archived experimental model locally for reproduction, save the block below (or merge into a local copy of `registry.yaml`) and point `INFERENCE_REGISTRY_PATH` at it:

```yaml
models:
  west_syriac-bibocr-v2-experimental:
    display_name: syriac-west-v2-experimental
    task: transcribe
    architecture: bibocr
    device: cpu
    host_eligibility: local
    line_crop: polygon-white
    line_crop_padding: 12
    versions:
      stable:
        weights_source: hf://nomikos-project/syriac-htr-calamari@stable
        hub_revision: ad47b7eafcc0b44117e7016c141cc288563cebe1
        artifact_sha256: 51f4d1f776fa8e4a33bbd52d848931c60d8c5c2ca9eadd46b461cdd6f71176ab

  east_syriac-bibocr-v2-experimental:
    display_name: syriac-east-v2-experimental
    task: transcribe
    architecture: bibocr
    device: cpu
    host_eligibility: local
    line_crop: polygon-white
    line_crop_padding: 12
    versions:
      stable:
        weights_source: hf://nomikos-project/east-syriac-htr-calamari@stable
        hub_revision: 1c3f52fc2949ddfd8db08e22c4da6bf91e6e7cf2
        artifact_sha256: 0df6016350ef87e9b57c12a34522f75f4641f390329a1d64b3a3fb28c22aa882
```
