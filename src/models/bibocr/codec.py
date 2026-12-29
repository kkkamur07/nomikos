"""Deterministic character codec and CTC decoding for Bibocr."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .textorder import TextOrder, require_text_order, to_display_order, to_logical_order


@dataclass(frozen=True)
class CtcFrame:
    """One CTC time step after softmax: greedy class plus the top alternatives."""

    start: int
    end: int
    token_id: int
    character: str
    probability: float
    top: tuple[tuple[str, float], ...]


def _display_character(character: str) -> str:
    return "∅" if character == "" else character


@dataclass(frozen=True)
class CharacterCodec:
    """A blank-first, character-level CTC vocabulary.

    ``text_order`` is the order of the model's CTC targets. ``encode`` and
    ``decode_ctc`` map ids one to one and never reorder.
    """

    charset: tuple[str, ...]
    text_order: TextOrder = "logical"

    @classmethod
    def from_texts(
        cls, texts: Iterable[str], *, text_order: TextOrder = "logical"
    ) -> CharacterCodec:
        require_text_order(text_order)
        characters: set[str] = set()
        for text in texts:
            characters.update(text)
            if text_order == "display":
                # Bidi mirroring can emit paired brackets (e.g. '[' -> ']') that do
                # not appear in the logical text; include both so strict CTC target
                # encoding never fails with OOV.
                characters.update(to_display_order(text))
        return cls(("", *sorted(characters)), text_order)

    def __post_init__(self) -> None:
        if (
            len(self.charset) < 2
            or self.charset[0] != ""
            or len(set(self.charset)) != len(self.charset)
        ):
            raise ValueError("A codec must have a unique blank entry at index zero.")
        require_text_order(self.text_order)

    @property
    def classes(self) -> int:
        return len(self.charset)

    def to_target_order(self, text: str) -> str:
        """Put logical text into the order the CTC targets use."""
        return to_display_order(text) if self.text_order == "display" else text

    def from_target_order(self, text: str) -> str:
        """Put decoded model output back into logical order."""
        return to_logical_order(text) if self.text_order == "display" else text

    def encode(self, text: str, *, strict: bool = True) -> Tensor:
        """Encode ``text`` as CTC target ids.

        ``strict=True`` (training) raises on a character outside the codec, so
        bad data fails fast. ``strict=False`` (evaluation) skips unknown
        characters in the loss targets only: the model cannot emit them, so the
        string-level CER/WER already count them as guaranteed errors, and this
        keeps a test split with rare unseen characters from crashing the eval.
        """
        ids = {character: index for index, character in enumerate(self.charset)}
        if not strict:
            return torch.tensor(
                [ids[character] for character in text if character in ids], dtype=torch.long
            )
        try:
            return torch.tensor([ids[character] for character in text], dtype=torch.long)
        except KeyError as error:
            raise ValueError(f"Character {error.args[0]!r} is absent from the codec.") from error

    def decode_ctc(self, token_ids: Sequence[int]) -> str:
        output: list[str] = []
        previous = -1
        for token_id in token_ids:
            if token_id != 0 and token_id != previous:
                output.append(self.charset[token_id])
            previous = token_id
        return "".join(output)

    def decode_logits(self, logits: Tensor, lengths: Tensor) -> list[str]:
        """Greedy-decode a batch into logical-order strings."""
        predictions = logits.argmax(dim=-1).detach().cpu()
        return [
            self.from_target_order(self.decode_ctc(row[: int(length)].tolist()))
            for row, length in zip(predictions, lengths.detach().cpu(), strict=True)
        ]

    def frame_distributions(
        self, logits: Tensor, length: int, *, top_k: int = 3
    ) -> list[CtcFrame]:
        """Softmax over classes at each valid time step, then merge repeated argmax runs."""
        if top_k < 1:
            raise ValueError("top_k must be at least one.")
        if length <= 0:
            return []
        probs = logits[:length].detach().float().softmax(dim=-1)
        greedy = probs.argmax(dim=-1)
        top_k = min(top_k, probs.shape[-1])
        top_prob, top_id = probs.topk(top_k, dim=-1)
        frames: list[CtcFrame] = []
        run_start = 0
        for index in range(int(length)):
            token_id = int(greedy[index])
            is_last = index + 1 == int(length)
            next_differs = not is_last and int(greedy[index + 1]) != token_id
            if not (is_last or next_differs):
                continue
            run_probs = probs[run_start : index + 1, token_id]
            weakest = run_start + int(run_probs.argmin())
            top = tuple(
                (_display_character(self.charset[int(class_id)]), float(probability))
                for class_id, probability in zip(top_id[weakest], top_prob[weakest], strict=True)
            )
            frames.append(
                CtcFrame(
                    start=run_start + 1,
                    end=index + 1,
                    token_id=token_id,
                    character=_display_character(self.charset[token_id]),
                    probability=float(run_probs.mean()),
                    top=top,
                )
            )
            run_start = index + 1
        return frames

    def format_frame_distributions(
        self,
        logits: Tensor,
        length: int,
        *,
        reference: str | None = None,
        top_k: int = 3,
    ) -> str:
        """Pretty-print greedy CTC path with the top softmax rivals at each run.

        GT and PRED are logical text; the frame rows follow the image columns.
        """
        frames = self.frame_distributions(logits, length, top_k=top_k)
        decoded = self.decode_ctc(logits[:length].argmax(dim=-1).detach().cpu().tolist())
        decoded = self.from_target_order(decoded)
        lines = []
        if reference is not None:
            lines.append(f"GT:   {reference}")
        lines.append(f"PRED: {decoded}")
        lines.append(f"{'t':<10}{'argmax':<8}{'p':<8}{'also'}")
        for frame in frames:
            span = (
                str(frame.start)
                if frame.start == frame.end
                else f"{frame.start}-{frame.end}"
            )
            rivals = "  ".join(
                f"{character} {probability:.2f}"
                for character, probability in frame.top
                if character != frame.character
            )
            mark = "  < low" if frame.probability < 0.5 else ""
            lines.append(
                f"{span:<10}{frame.character:<8}{frame.probability:<8.2f}{rivals}{mark}"
            )
        return "\n".join(lines)
