"""Reorder transcriptions between logical and display (visual) order.

Labels are stored in logical order: the first letter of a Syriac line comes
first in the string although it sits at the right edge of the image. CTC aligns
targets monotonically with the image columns, left to right, so right-to-left
lines are trained on their display order and predictions are turned back into
logical order. kraken and Calamari do the same.
"""

from __future__ import annotations

from typing import Literal, get_args

try:
    from bidi import get_display
except ImportError:  # python-bidi < 0.5
    from bidi.algorithm import get_display


TextOrder = Literal["display", "logical"]

# Checkpoint and ONNX metadata key. Files without it predate the reordering and
# hold models trained on logical order.
TEXT_ORDER_KEY = "text_order"


def to_display_order(text: str) -> str:
    """Return ``text`` as it reads left to right on the page.

    The base direction is detected from the text (``base_dir=None``), so
    left-to-right lines come back unchanged and combining marks stay behind
    their base letter.

    Caveat: because ``base_dir=None`` infers paragraph direction from the first
    strong directional character, a mixed RTL line ending with strong LTR
    characters (for example a Syriac line with a trailing Latin folio reference
    such as ``f.12r``) places the LTR run first in display order, so the
    inverse ``to_logical_order`` call detects an LTR base direction and does
    not round-trip the RTL word order.
    """
    return get_display(text, base_dir=None)


def to_logical_order(text: str) -> str:
    """Undo ``to_display_order``.

    ``get_display`` is its own inverse for pure right-to-left lines (including
    embedded digits and punctuation), so the same ``base_dir=None`` call is
    used both ways. Rare lines do not round trip — for example lines starting
    with a combining mark, or mixed RTL lines with trailing strong LTR runs
    such as Latin folio references; compare metrics against the original text,
    never against a reordered copy.
    """
    return get_display(text, base_dir=None)


def require_text_order(value: object) -> TextOrder:
    if value not in get_args(TextOrder):
        raise ValueError(f"text_order must be 'display' or 'logical', received {value!r}.")
    return value
