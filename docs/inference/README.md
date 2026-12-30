# Inference documentation

Models, registry, Hub weights, and the **inference agent** that runs them.

| Doc                                                      | When to read                                            |
| -------------------------------------------------------- | ------------------------------------------------------- |
| [models-and-datasets.md](models-and-datasets.md)                 | Runtime models (BibOCR v2/v3, PP-OCR, BLLA), dataset workflow, and current support |
| [archived-v1-models.md](archived-v1-models.md)                   | Archived Calamari V1 transcription model pins, crops, and metrics                  |
| [archived-experimental-models.md](archived-experimental-models.md) | Archived experimental 2026-12-29 Syriac model pins, crops, and metrics           |
| [adding-inference-models.md](adding-inference-models.md) | End-to-end checklist for a new segment/transcribe model                         |
| [ppocrv6-segmenter.md](ppocrv6-segmenter.md)             | PP-OCRv6 medium detection segmenter: adoption, serving, and end to end validation |

**Service implementation:** [`nomikos_inference/README.md`](../../nomikos_inference/README.md)  
**Domain vocabulary:** [`nomikos_inference/CONTEXT.md`](../../nomikos_inference/CONTEXT.md)  
**Install and release:** [`nomikos_inference/README.md`](../../nomikos_inference/README.md#install)  
**Hub publish/fetch:** [`scripts/hf/README.md`](../../scripts/hf/README.md)

Back to [docs index](../README.md).
