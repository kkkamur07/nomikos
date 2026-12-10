"""Language provenance for language-specific OCR evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path


LANGUAGES = ("greek", "armenian", "syriac", "coptic")


def language_labels(data_root: Path, split: str, image_names: Sequence[str]) -> list[str]:
    """Return each sample's language from the processed data layout."""
    if data_root.parent.name in LANGUAGES:
        return [data_root.parent.name] * len(image_names)
    return ["unknown"] * len(image_names)


def language_indices(labels: Sequence[str]) -> dict[str, list[int]]:
    """Return dataset indices for each recognized language."""
    indices = {language: [] for language in LANGUAGES}
    for index, language in enumerate(labels):
        if language in indices:
            indices[language].append(index)
    return {language: values for language, values in indices.items() if values}
