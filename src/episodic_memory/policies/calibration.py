"""Balanced calibration: every candidate family is executed equally often under each finish."""

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

from episodic_memory.core.errors import ValidationError
from episodic_memory.core.types import checked_int
from episodic_memory.policies.scripted_grasp import GraspCandidate

Finish = Literal["matte", "glossy"]
FINISHES: Final[tuple[Finish, ...]] = ("matte", "glossy")
ATTEMPTS_PER_CELL: Final = 8  # per family per finish

_ORDER_STREAM: Final = 11  # M3 used 1, the scheduler uses 10 and 12


class CalibrationCoverageError(RuntimeError):
    """Some family has too few executed calibration attempts under some finish."""


@dataclass(frozen=True, slots=True)
class CalibrationChoice:
    """One planned calibration attempt."""

    finish: Finish
    family: str
    candidate_id: str


def plan_calibration(
    seed: int, candidates: Sequence[GraspCandidate]
) -> tuple[CalibrationChoice, ...]:
    """Every calibration attempt of a seed, in seeded order.

    Each family gets `ATTEMPTS_PER_CELL` attempts per finish, rotating through its candidates in
    base-rank order.

    Raises:
        ValidationError: if the seed is not a non-negative int, or there are no candidates.
    """
    checked_int("seed", seed, least=0)
    if not candidates:
        raise ValidationError("calibration needs at least one candidate")
    families: defaultdict[str, list[GraspCandidate]] = defaultdict(list)
    for candidate in candidates:
        families[candidate.family].append(candidate)
    for members in families.values():
        members.sort(key=lambda candidate: candidate.base_rank)
    cells = [
        CalibrationChoice(finish, family, members[i % len(members)].candidate_id)
        for finish in FINISHES
        for family, members in families.items()
        for i in range(ATTEMPTS_PER_CELL)
    ]
    order = np.random.default_rng([seed, _ORDER_STREAM]).permutation(len(cells))
    return tuple(cells[k] for k in order)


def coverage(executed: Iterable[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """Count executed attempts per (finish, family)."""
    return dict(Counter(executed))


def require_coverage(
    counts: Mapping[tuple[str, str], int],
    families: Collection[str],
    *,
    minimum: int = ATTEMPTS_PER_CELL,
) -> None:
    """Check that every family has enough attempts under every finish.

    Raises:
        CalibrationCoverageError: names every short cell and its count.
    """
    short = [
        f"{finish} {family}: {counts.get((finish, family), 0)}"
        for finish in FINISHES
        for family in families
        if counts.get((finish, family), 0) < minimum
    ]
    if short:
        raise CalibrationCoverageError(
            f"calibration needs {minimum} attempts per family per finish, got {', '.join(short)}"
        )
