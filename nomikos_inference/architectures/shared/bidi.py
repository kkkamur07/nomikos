"""Pure-Python UAX #9 bidi reordering with Rule L3 for display-order OCR models.

BibOCR models trained with ``text_order="display"`` emit CTC predictions in
visual left-to-right order produced by ``python-bidi`` (Rust ``unicode-bidi``),
which keeps combining marks after their base character (UAX #9 Rule L3).
This module exposes an L3-enabled reordering helper built on the vendored
pure-Python UAX #9 engine in ``ppocr_rec.bidi`` so ``nomikos_inference`` keeps
zero extra wheel dependencies while matching ``python-bidi`` and preserving
1:1 ``character_confidences`` alignment.
"""

from __future__ import annotations

from typing import Literal

from nomikos_inference.architectures.ppocr_rec.bidi import get_display_map


def get_display_map_l3(
    text: str,
    base_dir: Literal["L", "R"] | None = None,
) -> tuple[str, list[int]]:
    """Reorder ``text`` under UAX #9 including Rule L3 and return ``(reordered, order)``."""
    return get_display_map(text, base_dir, apply_l3=True)


def reorder_display_to_logical(
    text: str,
    confidences: list[float],
) -> tuple[str, list[float]]:
    """Convert display-order text and per-character confidences to logical order (Rule L3)."""
    logical_text, order = get_display_map_l3(text, None)
    return logical_text, [confidences[index] for index in order]


__all__ = ["get_display_map_l3", "reorder_display_to_logical"]
