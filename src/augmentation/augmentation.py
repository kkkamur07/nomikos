"""Slots for one original plus five augmented copies, configurable by tier.

Every training line is shown once as the original (variant 0) and five times
as an augmented copy (variants 1..5). Each copy belongs to a tier, and the
number of operations per copy is fixed by its tier:

* ``none``: identical copy of the original, no augmentation at all
* ``easy``: three light ops
* ``mild``: two mild ops
* ``hard``: one heavy op
* ``all``: three ops drawn uniformly from the union of the easy, mild and hard
  pools, redrawn for every copy at every access
* ``random``: the copy draws one of easy / mild / hard uniformly at every
  access (so the tier re-rolls each epoch) and then behaves exactly like a
  copy of that tier: the tier's usual chained op count (easy 3, mild 2,
  hard 1), each op drawn uniformly from the tier's pool. Only the tier
  allocation is random; the within-tier logic is identical to fixed copies.

How many of the five copies go to each tier is set by a ``copies`` mapping
(for example from the augmentation config) and turned into a plan with
:func:`build_variant_plan`. The counts must sum to :data:`TOTAL_COPIES`.
``random`` plan entries keep :data:`RANDOM_STRENGTH` as their tier; callers
materialize the drawn tier with :func:`resolve_random_strength` right before
applying the ops.

``build_variant_plan`` also takes ``operations_per_copy``: when set, every
augmented copy applies exactly that many ops instead of its tier's default.
The tier-segregation study does NOT use it — both arms keep the 3/2/1 chains
and differ only in tier allocation (fixed 2/2/1 vs i.i.d. uniform 1/3).
"""

from __future__ import annotations

import random as _random
from collections.abc import Mapping

# Fixed number of operations applied to one copy of each tier, in plan order.
OPERATIONS_PER_STRENGTH: dict[str, int] = {
    "none": 0,
    "easy": 3,
    "mild": 2,
    "hard": 1,
    "all": 3,
}

# A "random" copy picks its tier from this pool on every access and then
# applies that tier's usual chained op count (easy 3 / mild 2 / hard 1),
# unless the plan was built with an explicit operations_per_copy.
RANDOM_STRENGTH = "random"
RANDOM_POOL: tuple[str, ...] = ("easy", "mild", "hard")
# Plan placeholder for random entries: "use the drawn tier's default count".
RANDOM_OPERATION_COUNT = -1

# Number of augmented copies per line (the original is shown in addition).
TOTAL_COPIES = 5

# Default split of the five copies: 2 easy, 2 mild, 1 hard.
DEFAULT_COPIES: dict[str, int] = {"none": 0, "easy": 2, "mild": 2, "hard": 1, "all": 0}


def build_variant_plan(
    copies: Mapping[str, int],
    operations_per_copy: int | None = None,
) -> tuple[tuple[str, int], ...]:
    """Turn per-tier copy counts into an ordered ``(strength, operation_count)`` plan.

    Missing tiers count as zero. The counts must be non-negative integers that
    sum to :data:`TOTAL_COPIES`. The plan is ordered none, easy, mild, hard,
    random. ``operations_per_copy`` overrides every augmented copy's op count
    (``none`` copies always stay untouched); ``None`` keeps the per-tier
    defaults (easy 3, mild 2, hard 1, random :data:`RANDOM_OPS_PER_COPY`).
    """
    if operations_per_copy is not None:
        if (
            isinstance(operations_per_copy, bool)
            or not isinstance(operations_per_copy, int)
            or operations_per_copy < 1
        ):
            raise ValueError(
                f"operations_per_copy must be a positive integer or None, "
                f"got {operations_per_copy!r}."
            )
    known = {**OPERATIONS_PER_STRENGTH, RANDOM_STRENGTH: RANDOM_OPERATION_COUNT}
    if operations_per_copy is not None:
        known = {
            strength: (0 if strength == "none" else operations_per_copy)
            for strength in known
        }
    unknown = sorted(set(copies) - set(known))
    if unknown:
        raise ValueError(
            f"Unknown augmentation tiers {unknown}; expected a subset of {list(known)}."
        )
    for strength, count in copies.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(
                f"Augmentation copies for {strength!r} must be a non-negative integer, "
                f"got {count!r}."
            )
    total = sum(copies.values())
    if total != TOTAL_COPIES:
        raise ValueError(
            f"Augmentation copies sum to {total}, but must sum to exactly {TOTAL_COPIES} "
            f"(got {dict(copies)})."
        )
    plan: list[tuple[str, int]] = []
    for strength, operation_count in known.items():
        plan.extend([(strength, operation_count)] * copies.get(strength, 0))
    return tuple(plan)


def resolve_random_strength(strength: str, operation_count: int) -> tuple[str, int]:
    """Materialize a ``random`` plan entry into a concrete tier and op count.

    Non-random entries pass through unchanged. A ``random`` entry draws its
    tier uniformly on every call (so it re-rolls each epoch). The op count is
    the drawn tier's usual chain length (easy 3 / mild 2 / hard 1) when the
    plan holds the :data:`RANDOM_OPERATION_COUNT` placeholder, or the plan's
    explicit ``operations_per_copy`` otherwise. The ops themselves are drawn
    uniformly within the tier by the augmentation executor.
    """
    if strength != RANDOM_STRENGTH:
        return strength, operation_count
    drawn = _random.choice(RANDOM_POOL)
    if operation_count == RANDOM_OPERATION_COUNT:
        return drawn, OPERATIONS_PER_STRENGTH[drawn]
    return drawn, operation_count


AUGMENTED_VARIANT_PLAN: tuple[tuple[str, int], ...] = build_variant_plan(DEFAULT_COPIES)

EXPECTED_N_AUGMENTATIONS = TOTAL_COPIES


def plan_for_augmented_variant(
    variant: int,
    plan: tuple[tuple[str, int], ...] = AUGMENTED_VARIANT_PLAN,
) -> tuple[str, int]:
    """Return ``(strength, operation_count)`` for an augmented variant index."""
    if variant < 1 or variant > len(plan):
        raise ValueError(f"Augmented variant must be between 1 and {len(plan)}, got {variant}.")
    return plan[variant - 1]
