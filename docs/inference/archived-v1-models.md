# Archived V1 Transcription Models (Calamari)

The four Calamari V1 transcription models (`greek-calamari-v1`, `armenian-calamari-v1`, `coptic-calamari-v1`, and `syriac-calamari-v2`) were retired from active `nomikos_inference/registry.yaml` on 2026-12-21 in favor of the V2 transcription models (`greek-bibocr-v2`, `armenian-bibocr-v2`, `coptic-bibocr-v2`, `west_syriac-bibocr-v2`, and `syriac-ppocr-v1`).

> **Note:** Segmentation V1 (`blla-segment`, display name `seg-v1`) and Segmentation V2 (`ppocr-segment`, display name `seg-v2`) remain active in `nomikos_inference/registry.yaml`.

This document preserves every artifact pin, preprocessing parameter, and evaluation metric for provenance and GitHub release archival. In production databases, these rows are deactivated (marked `"archived": true` in `inference_models.default_params`) rather than hard-deleted so historical `jobs` and transcription provenance remain intact.

## Summary

| Model ID | Display Name | Architecture | Line Crop (Padding) | Test CER | Codec Size | Weights Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `greek-calamari-v1` | `greek-v1` | `calamari` | `polygon-white` (`0` px) | `0.226` (Grec1360: `0.050` @ 0 px) | 259 chars | `hf://nomikos-project/greek-htr-calamari@stable` |
| `armenian-calamari-v1` | `armenian-v1` | `calamari` | `polygon-white` (`12` px) | `0.072` (MS_UCLA_MS: 664/819 exact) | 96 chars | `hf://nomikos-project/armenian-htr-calamari@stable` |
| `coptic-calamari-v1` | `coptic-v1` | `calamari` | `polygon-white` (`12` px) | `0.0823` (Platform 2823 lines: `0.0177`) | 39 chars | `hf://nomikos-project/coptic-htr-calamari@stable` |
| `syriac-calamari-v2` | *(retired; none)* | `calamari` | `polygon-white` (`12` px) | `0.210` (EastSyriac Ch4: `0.29`) | 71 chars | `hf://nomikos-project/syriac-htr-calamari@stable` |

## Shared Architecture & Preprocessing Notes

All four models were trained with the in-house PyTorch Calamari trainer (`calamari-pytorch-v1` checkpoint format):
- **Topology:** CNN followed by 2 stacked bidirectional LSTMs (`lstm_layers: 2`, state-dict indices `layers.4` and `layers.6`), line height `48`, blank index `0`, temperature `-1.0`.
- **Input preprocessing:** Grayscale, aspect-preserving bilinear resize to the graph's line height, raw `uint8`, no inversion, no dewarp, no tensor padding.
- **Line crop:** `polygon-white` (polygon mask on a white canvas), widened by `line_crop_padding` before masking (`0` px for Greek; `12` px for Armenian, Coptic, and Syriac; see ADR 0007).
- **Runtime metadata:** ONNX `best.onnx` stores codec, line height, blank index, and temperature in `metadata_props`. The `artifact_sha256` below pins `best.onnx` (ADR 0006).

---

## Model Details

### 1. `greek-calamari-v1` (`greek-v1`)

- **Model ID:** `greek-calamari-v1`
- **Display Name:** `greek-v1`
- **Task:** `transcribe`
- **Architecture:** `calamari`
- **Device:** `cpu`
- **Host Eligibility:** `local`
- **Line Crop:** `polygon-white`
- **Line Crop Padding:** `0`
- **Weights Source:** `hf://nomikos-project/greek-htr-calamari@stable`
- **Hub Revision:** `f281965c2828df55f1b59cea70485cbec345bf86`
- **Artifact SHA-256 (`best.onnx`):** `ad92239e4c66096c833ae70c756529212adf10472fbe3ce1b558baa18a24006b`
- **Test Metrics & Notes:**
  - Test CER: `0.226` over a 259-character polytonic Greek codec.
  - Whole Grec1360 corpus (204 lines, measured 2026-09-07): `125/204` exact at padding `0` (CER `0.050`) vs `0/204` exact at padding `12` (CER `0.304`).
  - Replaced by: `greek-bibocr-v2` (`greek-v2`).

### 2. `armenian-calamari-v1` (`armenian-v1`)

- **Model ID:** `armenian-calamari-v1`
- **Display Name:** `armenian-v1`
- **Task:** `transcribe`
- **Architecture:** `calamari`
- **Device:** `cpu`
- **Host Eligibility:** `local`
- **Line Crop:** `polygon-white`
- **Line Crop Padding:** `12`
- **Weights Source:** `hf://nomikos-project/armenian-htr-calamari@stable`
- **Hub Revision:** `ed5d74237509a88ab70a9b84fd130b867c9da609`
- **Artifact SHA-256 (`best.onnx`):** `70f1f652bcbe2bc82d447081f719cd9a340e438e68212334f53fd24e2c51e34d`
- **Test Metrics & Notes:**
  - Test CER: `0.072` over a 96-character codec (trained on baseline-paired Transkribus XML ground truth).
  - Full `MS_UCLA_MS` document (measured 2026-09-07): `664/819` lines exact at padding `12`.
  - Replaced by: `armenian-bibocr-v2` (`armenian-v2`).

### 3. `coptic-calamari-v1` (`coptic-v1`)

- **Model ID:** `coptic-calamari-v1`
- **Display Name:** `coptic-v1`
- **Task:** `transcribe`
- **Architecture:** `calamari`
- **Device:** `cpu`
- **Host Eligibility:** `local`
- **Line Crop:** `polygon-white`
- **Line Crop Padding:** `12`
- **Weights Source:** `hf://nomikos-project/coptic-htr-calamari@stable`
- **Hub Revision:** `b103b5624ce0bc9b2a80bb937fc9cdb9f3042ba1`
- **Artifact SHA-256 (`best.onnx`):** `a5a70eb2b3c67000961da21d6f462da070dc7d35f3d1833de1ae5cd3d40096c2`
- **Prior Superseded Revision (unservable):**
  - `hub_revision`: `bdaa22d3330815221663ec8ef24027898f60ffbb`
  - `artifact_sha256`: `e54a97b7c533e7e98a6731ab364745d7adb86eecfa1402fcfa81ca730695de45`
  - Missing `temperature` metadata and frozen time axis (length 8); replaced by `b103b562` (fresh export of the same `best.pt`).
- **Test Metrics & Notes:**
  - Test CER: `0.0823`, WER: `0.591`, exact match: `0.431` over a 39-character codec (283 test lines).
  - Measured 2026-09-18 on 2,823 platform Coptic project lines through `best.pt` at batch size 1: CER `0.0177` at padding `12` vs `0.1890` at padding `0` (minimum flat across 10–12; `b103b562` verified 2,823/2,823 lines byte-identical to `best.pt`).
  - Replaced by: `coptic-bibocr-v2` (`coptic-v2`).

### 4. `syriac-calamari-v2` *(retired catalog row)*

- **Model ID:** `syriac-calamari-v2`
- **Display Name:** *(none — retired from platform catalog on 2026-10-11)*
- **Task:** `transcribe`
- **Architecture:** `calamari`
- **Device:** `cpu`
- **Host Eligibility:** `local`
- **Line Crop:** `polygon-white`
- **Line Crop Padding:** `12`
- **Weights Source:** `hf://nomikos-project/syriac-htr-calamari@stable`
- **Hub Revision:** `a19a2368fe7d9e607a71b7817f0cac819a91320a`
- **Artifact SHA-256 (`best.onnx`):** `f890eb1a46a51dd7c93636f74d5ceb2831676bd64311ece8c719df12980514a4`
- **Prior Superseded Revision (single-BiLSTM):**
  - `hub_revision`: `5ff715e873f1ae3f325ebea4d2c4a95eb5094601`
  - `artifact_sha256`: `3cb01b58be5809032318c717c079a5b681a87074a372ea4334b9767c67ce301c`
- **Test Metrics & Notes:**
  - Test CER: `0.210` over a 71-character codec.
  - EastSyriac Chapter4 (504 lines): `0/504` exact, CER `0.29` (charset lacked ASCII full stop and colon, present in 490/504 lines).
  - Replaced by: `syriac-ppocr-v1` (`syriac-v2`) and `west_syriac-bibocr-v2` (`syriac-west-v2`).

---

## Archived Registry YAML Snapshot

To run any of these archived models locally for reproduction, save the block below (or merge into a local copy of `registry.yaml`) and point `INFERENCE_REGISTRY_PATH` at it:

```yaml
models:
  greek-calamari-v1:
    display_name: greek-v1
    task: transcribe
    architecture: calamari
    device: cpu
    host_eligibility: local
    line_crop: polygon-white
    line_crop_padding: 0
    versions:
      stable:
        weights_source: hf://nomikos-project/greek-htr-calamari@stable
        hub_revision: f281965c2828df55f1b59cea70485cbec345bf86
        artifact_sha256: ad92239e4c66096c833ae70c756529212adf10472fbe3ce1b558baa18a24006b

  armenian-calamari-v1:
    display_name: armenian-v1
    task: transcribe
    architecture: calamari
    device: cpu
    host_eligibility: local
    line_crop: polygon-white
    line_crop_padding: 12
    versions:
      stable:
        weights_source: hf://nomikos-project/armenian-htr-calamari@stable
        hub_revision: ed5d74237509a88ab70a9b84fd130b867c9da609
        artifact_sha256: 70f1f652bcbe2bc82d447081f719cd9a340e438e68212334f53fd24e2c51e34d

  coptic-calamari-v1:
    display_name: coptic-v1
    task: transcribe
    architecture: calamari
    device: cpu
    host_eligibility: local
    line_crop: polygon-white
    line_crop_padding: 12
    versions:
      stable:
        weights_source: hf://nomikos-project/coptic-htr-calamari@stable
        hub_revision: b103b5624ce0bc9b2a80bb937fc9cdb9f3042ba1
        artifact_sha256: a5a70eb2b3c67000961da21d6f462da070dc7d35f3d1833de1ae5cd3d40096c2

  syriac-calamari-v2:
    task: transcribe
    architecture: calamari
    device: cpu
    host_eligibility: local
    line_crop: polygon-white
    line_crop_padding: 12
    versions:
      stable:
        weights_source: hf://nomikos-project/syriac-htr-calamari@stable
        hub_revision: a19a2368fe7d9e607a71b7817f0cac819a91320a
        artifact_sha256: f890eb1a46a51dd7c93636f74d5ceb2831676bd64311ece8c719df12980514a4
```
