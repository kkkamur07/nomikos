"""Shared framework-independent OCR text metrics."""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Any


try:
    from rapidfuzz.distance import Levenshtein as _rapidfuzz_levenshtein
except ImportError:  # pragma: no cover - optional fast path
    _rapidfuzz_levenshtein = None


def edit_distance(reference: Sequence[Any], prediction: Sequence[Any]) -> int:
    """Return the Levenshtein distance between two sequences."""
    if _rapidfuzz_levenshtein is not None:
        return int(_rapidfuzz_levenshtein.distance(reference, prediction))
    previous_row = list(range(len(prediction) + 1))
    for reference_index, reference_item in enumerate(reference, start=1):
        current_row = [reference_index]
        for prediction_index, prediction_item in enumerate(prediction, start=1):
            current_row.append(
                min(
                    current_row[-1] + 1,
                    previous_row[prediction_index] + 1,
                    previous_row[prediction_index - 1] + (reference_item != prediction_item),
                )
            )
        previous_row = current_row
    return previous_row[-1]


def _words(text: str) -> list[str]:
    return text.split()


def grapheme_clusters(text: str) -> list[str]:
    """Split ``text`` into user-perceived characters: base plus combining marks.

    Unicode flags combining marks (category M*) as attaching to the previous
    codepoint, so this is mechanical and language-independent. For NFC Greek
    and Armenian it equals the codepoint split; for Syriac and Coptic, whose
    marks have no precomposed forms, a pointed letter becomes one cluster. A
    leading orphan mark (no base before it) counts as its own cluster.
    """
    clusters: list[str] = []
    for character in text:
        if clusters and unicodedata.category(character).startswith("M"):
            clusters[-1] += character
        else:
            clusters.append(character)
    return clusters


def compute_text_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
) -> dict[str, float]:
    """Compute corpus CER, grapheme char_cer, WER, exact-match, and SROIE metrics."""
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have the same length.")
    if not references:
        return {
            "cer": 0.0,
            "char_cer": 0.0,
            "wer": 0.0,
            "exact_match": 0.0,
            "sroie_precision": 0.0,
            "sroie_recall": 0.0,
            "sroie_f1": 0.0,
            "n_samples": 0.0,
            "character_edits": 0.0,
            "reference_characters": 0.0,
            "word_edits": 0.0,
            "reference_words": 0.0,
        }

    character_edits = 0
    reference_characters = 0
    cluster_edits = 0
    reference_clusters = 0
    word_edits = 0
    reference_words = 0
    exact_matches = 0
    matched_sroie_words = 0
    predicted_sroie_words = 0
    reference_sroie_words = 0

    for reference, prediction in zip(references, predictions, strict=True):
        character_edits += edit_distance(reference, prediction)
        reference_characters += len(reference)
        reference_grapheme = grapheme_clusters(reference)
        cluster_edits += edit_distance(reference_grapheme, grapheme_clusters(prediction))
        reference_clusters += len(reference_grapheme)
        exact_matches += int(reference == prediction)

        reference_tokens = _words(reference)
        prediction_tokens = _words(prediction)
        word_edits += edit_distance(reference_tokens, prediction_tokens)
        reference_words += len(reference_tokens)

        reference_counter = Counter(reference_tokens)
        prediction_counter = Counter(prediction_tokens)
        matched_sroie_words += sum((reference_counter & prediction_counter).values())
        reference_sroie_words += len(reference_tokens)
        predicted_sroie_words += len(prediction_tokens)

    cer = character_edits / reference_characters if reference_characters else 0.0
    char_cer = cluster_edits / reference_clusters if reference_clusters else 0.0
    wer = word_edits / reference_words if reference_words else 0.0
    exact_match = exact_matches / len(references)
    sroie_precision = matched_sroie_words / predicted_sroie_words if predicted_sroie_words else 0.0
    sroie_recall = matched_sroie_words / reference_sroie_words if reference_sroie_words else 0.0
    sroie_f1 = (
        2 * sroie_precision * sroie_recall / (sroie_precision + sroie_recall)
        if sroie_precision + sroie_recall
        else 0.0
    )
    return {
        "cer": cer,
        "char_cer": char_cer,
        "wer": wer,
        "exact_match": exact_match,
        "sroie_precision": sroie_precision,
        "sroie_recall": sroie_recall,
        "sroie_f1": sroie_f1,
    }


def _reference_length_bins(
    references: Sequence[str],
    *,
    bins: int = 10,
) -> list[tuple[int, int, list[int]]]:
    """Group reference strings into equal-width character-length bins."""
    if bins < 1:
        raise ValueError("bins must be at least one.")
    if not references:
        return []
    lengths = [len(reference) for reference in references]
    minimum = min(lengths)
    maximum = max(lengths)
    width = max(1, -(-(maximum - minimum + 1) // bins))
    grouped: list[tuple[int, int, list[int]]] = []
    for lower in range(minimum, maximum + 1, width):
        upper = min(maximum, lower + width - 1)
        indices = [index for index, length in enumerate(lengths) if lower <= length <= upper]
        if indices:
            grouped.append((lower, upper, indices))
    return grouped


def compute_reference_length_counts(
    references: Sequence[str],
    *,
    bins: int = 10,
) -> dict[str, float]:
    """Count how many references fall in each character-length bin."""
    metrics: dict[str, float] = {}
    for lower, upper, indices in _reference_length_bins(references, bins=bins):
        metrics[f"sequence_length_{lower:03d}_{upper:03d}_samples"] = float(len(indices))
    return metrics


def compute_sequence_length_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    bins: int = 10,
) -> dict[str, float]:
    """Measure character errors across equal-width reference-length bins.

    Every bin reports its sample count, reference-character count, edit count,
    and CER. Bin names contain their inclusive character-length bounds, which
    keeps the resulting metrics interpretable in scalar logging systems.
    """
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have the same length.")
    if not references:
        return {}

    metrics: dict[str, float] = {}
    for lower, upper, indices in _reference_length_bins(references, bins=bins):
        selected = [(references[index], predictions[index]) for index in indices]
        character_edits = sum(
            edit_distance(reference, prediction) for reference, prediction in selected
        )
        reference_characters = sum(len(reference) for reference, _ in selected)
        prefix = f"sequence_length_{lower:03d}_{upper:03d}"
        metrics.update(
            {
                f"{prefix}_samples": float(len(selected)),
                f"{prefix}_reference_characters": float(reference_characters),
                f"{prefix}_character_errors": float(character_edits),
                f"{prefix}_cer": (
                    character_edits / reference_characters if reference_characters else 0.0
                ),
            }
        )
    return metrics
