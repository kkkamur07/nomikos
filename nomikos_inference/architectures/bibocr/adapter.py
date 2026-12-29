"""BibOCR transcription on the ONNX Runtime CPU runtime (ADR 0006).

The Hub artifact is ``best.onnx`` (format ``bibocr-onnx-v1``): a ResNet-encoder
+ BiLSTM CTC graph that carries its own codec, line height, blank index, and
input polarity (``ink_bright``, ``paper_value=0``) in ``metadata_props``.
Inputs are center-normalized and inverted to ink-bright before running the
session, reproducing ``src/models/bibocr/centernorm.py::load_line_image_centernorm``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np

from nomikos_inference.architectures.artifact import ArtifactHandle, resolve_artifact
from nomikos_inference.architectures.bibocr.preprocessing import (
    preprocess_line_image_bytes_to_bibocr_tensor,
)
from nomikos_inference.architectures.shared.bidi import reorder_display_to_logical
from nomikos_inference.architectures.shared.onnx_session import (
    OnnxSession,
    cached_session_loader,
    open_checked_session,
)
from nomikos_inference.architectures.shared.transcribe import (
    TranscribeLineFailure,
    reject_fully_failed_batch,
    response_from_decoded,
)
from nomikos_inference.contracts.transcribe import TranscribeRunResponse

BIBOCR_ARTIFACT_SUFFIXES = frozenset({".onnx"})
TextOrder = Literal["display", "logical"]


class BibocrUnavailableError(RuntimeError):
    """Raised when a BibOCR runtime artifact cannot be used."""


def _metadata_int(metadata: Mapping[str, str], key: str, *, minimum: int) -> int:
    try:
        value = int(metadata[key])
    except (KeyError, TypeError, ValueError) as error:
        raise BibocrUnavailableError(f"BibOCR ONNX metadata has invalid {key}") from error
    if value < minimum:
        raise BibocrUnavailableError(f"BibOCR ONNX metadata has invalid {key}")
    return value


def _checked_charset(metadata: Mapping[str, str], classes: int) -> list[str]:
    charset_value = metadata.get("charset")
    if charset_value is None:
        raise BibocrUnavailableError("BibOCR ONNX artifact has no codec metadata")
    try:
        charset = json.loads(charset_value)
    except (json.JSONDecodeError, TypeError) as error:
        raise BibocrUnavailableError("BibOCR ONNX artifact has invalid codec metadata") from error
    if (
        not isinstance(charset, list)
        or len(charset) != classes
        or not all(isinstance(character, str) for character in charset)
        or charset[0] != ""
    ):
        raise BibocrUnavailableError("BibOCR ONNX artifact has invalid codec metadata")
    return charset


def _checked_text_order(metadata: Mapping[str, str]) -> TextOrder:
    text_order = metadata.get("text_order", "logical")
    if text_order == "display":
        return "display"
    if text_order == "logical":
        return "logical"
    raise BibocrUnavailableError(
        f"BibOCR ONNX artifact has an unsupported text_order: {text_order!r}"
    )


def _checked_bibocr_session(
    session: OnnxSession,
) -> tuple[OnnxSession, list[str], int, TextOrder]:
    """Validate metadata and IO signature of a ``bibocr-onnx-v1`` graph."""
    metadata = session.get_modelmeta().custom_metadata_map
    if metadata.get("format") != "bibocr-onnx-v1":
        raise BibocrUnavailableError("unsupported BibOCR ONNX artifact format")
    classes = _metadata_int(metadata, "classes", minimum=2)
    line_height = _metadata_int(metadata, "line_height", minimum=1)
    if metadata.get("blank_index") != "0":
        raise BibocrUnavailableError("BibOCR ONNX artifact has an unsupported blank index")
    if metadata.get("input_polarity") != "ink_bright":
        raise BibocrUnavailableError("BibOCR ONNX artifact has an unsupported input polarity")
    if metadata.get("paper_value") != "0":
        raise BibocrUnavailableError("BibOCR ONNX artifact has an unsupported paper value")
    text_order = _checked_text_order(metadata)
    charset = _checked_charset(metadata, classes)
    if not {"image", "image_lengths"}.issubset({input_.name for input_ in session.get_inputs()}):
        raise BibocrUnavailableError("BibOCR ONNX artifact has incompatible inputs")
    if not {"logits", "out_len"}.issubset({output.name for output in session.get_outputs()}):
        raise BibocrUnavailableError("BibOCR ONNX artifact has incompatible outputs")
    return session, charset, line_height, text_order


@cached_session_loader("bibocr", unavailable=BibocrUnavailableError)
def _load_session(
    model_path: str,
    fingerprint: tuple[int, int] | None = None,
) -> tuple[OnnxSession, list[str], int, TextOrder]:
    """Open a session and read the codec the graph carries with it."""
    return open_checked_session(
        model_path,
        unavailable=BibocrUnavailableError,
        missing_runtime_message="onnxruntime is required for the BibOCR runtime",
        load_failure_message="unable to load BibOCR ONNX artifact",
        check=_checked_bibocr_session,
    )


def _decode_greedy(
    softmax: np.ndarray,
    *,
    charset: list[str],
) -> tuple[str, list[float]]:
    """Collapse CTC greedy labels exactly as ``src/models/bibocr/codec.py`` does."""
    labels = np.argmax(softmax, axis=1)
    text_parts: list[str] = []
    confidences: list[float] = []
    last_label = 0

    for index, label in enumerate(labels):
        label = int(label)
        if label == 0:
            last_label = label
            continue
        if label != last_label:
            grapheme = charset[label] if label < len(charset) else ""
            for char in grapheme:
                text_parts.append(char)
                confidences.append(float(softmax[index, label]))
        elif confidences:
            confidences[-1] = max(confidences[-1], float(softmax[index, label]))
        last_label = label

    return "".join(text_parts), confidences


def run_bibocr_transcribe_many(
    line_images: list[bytes],
    *,
    checkpoint_path: Path,
    artifact_sha256: str | None = None,
) -> list[TranscribeRunResponse | TranscribeLineFailure]:
    if not line_images:
        raise ValueError("at least one line image is required")

    handle = resolve_artifact(
        checkpoint_path,
        label="BibOCR model",
        allowed_suffixes=BIBOCR_ARTIFACT_SUFFIXES,
        unusable_error=BibocrUnavailableError,
        unusable_message=f"BibOCR runtime requires an .onnx model: {checkpoint_path}",
        artifact_sha256=artifact_sha256,
    )
    return reject_fully_failed_batch(_run_onnx_transcribe_many(line_images, handle=handle))


def _run_onnx_transcribe_many(
    line_images: list[bytes],
    *,
    handle: ArtifactHandle,
) -> list[TranscribeRunResponse | TranscribeLineFailure]:
    session, charset, line_height, text_order = _load_session(handle.path, handle.fingerprint)

    responses: list[TranscribeRunResponse | TranscribeLineFailure] = []
    for index, image_bytes in enumerate(line_images):
        try:
            image = preprocess_line_image_bytes_to_bibocr_tensor(
                image_bytes,
                line_height=line_height,
            ).astype(np.float32, copy=False)
            outputs = session.run(
                ["logits", "out_len"],
                {
                    "image": image,
                    "image_lengths": np.asarray([image.shape[1]], dtype=np.int64),
                },
            )
            raw_logits = np.asarray(outputs[0], dtype=np.float32)
            out_len = max(0, min(int(np.asarray(outputs[1]).reshape(-1)[0]), raw_logits.shape[1]))
            logits = raw_logits[0, :out_len]
            if logits.shape[0] == 0:
                responses.append(response_from_decoded("", []))
                continue
            logits -= np.max(logits, axis=-1, keepdims=True)
            softmax = np.exp(logits)
            softmax /= np.sum(softmax, axis=-1, keepdims=True)
            text, confidences = _decode_greedy(softmax, charset=charset)
            if text_order == "display":
                text, confidences = reorder_display_to_logical(text, confidences)
            responses.append(response_from_decoded(text, confidences))
        except Exception as error:  # noqa: BLE001 - per-line isolation is the point
            responses.append(TranscribeLineFailure(index=index, error=error))
    return responses


def run_bibocr_transcribe(
    image_bytes: bytes,
    *,
    checkpoint_path: Path,
    artifact_sha256: str | None = None,
) -> TranscribeRunResponse:
    result = run_bibocr_transcribe_many(
        [image_bytes],
        checkpoint_path=checkpoint_path,
        artifact_sha256=artifact_sha256,
    )[0]
    if isinstance(result, TranscribeLineFailure):
        raise result.error
    return result


__all__ = [
    "BIBOCR_ARTIFACT_SUFFIXES",
    "BibocrUnavailableError",
    "TranscribeLineFailure",
    "run_bibocr_transcribe",
    "run_bibocr_transcribe_many",
]
