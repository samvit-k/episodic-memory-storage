"""Run-level metrics and bootstrap intervals, computed from exported rows only.

The unit of analysis is the run: one seed under one condition and track.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from episodic_memory.core.errors import ValidationError
from episodic_memory.core.types import SUCCESS_LABEL

METRICS: Final[tuple[str, ...]] = (
    "success_rate",
    "success_matte",
    "success_glossy",
    "success_block_1",
    "success_block_2",
    "success_block_3",
    "success_block_4",
    "repeated_slips",  # primary
    "repeated_slips_block_4",
    "glossy_failures",
    "attempts_to_recovery",
    "recovery_censored_blocks",
    "return_mean",
    "return_matte",
    "return_glossy",
    "steps_matte",
    "override_rate",
    "correct_override_rate",
    "harmful_override_rate",
    "false_veto_rate",
    "abstention_rate",
    "retrieval_precision",
    "failure_recall",
    "success_recall",
    "evidence_count",
    "evidence_weight",
    "filled_weight",
    "rerank_p50_ms",
    "rerank_p95_ms",
    "write_p50_ms",
    "write_p95_ms",
    "storage_bytes",
    "audit_completeness",
)
SLIP_LABEL: Final = "slip_during_lift"
VARIANTS_WITHOUT_MEMORY: Final = frozenset({"base", "finish_rule"})

_NO_MEMORY_REASON: Final = "memory_disabled"
_GLOSSY_BLOCKS: Final = (2, 4)


@dataclass(frozen=True, slots=True)
class AttemptRow:
    """One online attempt. The fields are the columns of attempts.csv."""

    track: str
    condition: str
    variant: str
    seed: int
    index: int  # 0-based among the online attempts
    block_index: int  # 1 to 4
    finish: str
    condition_key: str  # equal when finish, pose and hidden physics are equal
    candidate_id: str
    candidate_family: str
    selector_source: str
    override: bool
    outcome: str
    return_value: float
    steps: int
    glossy_slip_before: int  # earlier glossy slips in the records this run had
    winner_candidate_id: str | None
    fallback_reason: str | None
    support: float
    margin: float
    # Sums over the candidates.
    evidence_n: int
    relevant_n: int
    failure_hits: int
    failure_possible: int
    success_hits: int
    success_possible: int
    # Means over the candidates, after the weight cap.
    evidence_count: float
    evidence_weight: float
    retrieved_weight: float
    filled_weight: float
    capped_candidates: int
    filled_n: int
    filled_failures: int
    evidence_key: str  # equal when every candidate has the same evidence IDs
    audit_ok: bool

    @property
    def succeeded(self) -> bool:
        return self.outcome == SUCCESS_LABEL


@dataclass(frozen=True, slots=True)
class TimingRow:
    """Measured durations of one online attempt."""

    track: str
    condition: str
    seed: int
    index: int
    latency_ms: float
    write_ms: float


@dataclass(frozen=True, slots=True)
class RunRow:
    """One run. Decision and audit counts include calibration."""

    track: str
    condition: str
    variant: str
    seed: int
    run_id: str
    config_hash: str
    decisions: int
    audits_ok: int
    issues: int
    database_bytes: int
    trajectory_bytes: int
    wall_s: float
    peak_rss_bytes: int  # of the process up to the end of this run


@dataclass(frozen=True, slots=True)
class Interval:
    """A mean over seeds with its 95% percentile bootstrap interval."""

    n: int
    mean: float | None
    low: float | None
    high: float | None
    degenerate: bool  # no variation between seeds, which is not certainty


def run_metrics(
    rows: Sequence[AttemptRow],
    base: Sequence[AttemptRow],
    timings: Sequence[TimingRow],
    run: RunRow,
) -> dict[str, float | None]:
    """Every metric of one run, in the order of `METRICS`. None means undefined for this run.

    `base` holds the same seed's online base run. Attempts do not depend on earlier ones, so its
    attempt i shows what the base choice would have done at attempt i.

    Raises:
        ValidationError: if the rows belong to several runs, or do not pair with `base` or
            `timings`.
    """
    rows, base = _by_index(rows), _by_index(base)
    _check_pairs(rows, base, timings, run)
    uses_memory = run.variant not in VARIANTS_WITHOUT_MEMORY
    matte = [row for row in rows if row.finish == "matte"]
    glossy = [row for row in rows if row.finish == "glossy"]
    repeated = [row for row in glossy if row.outcome == SLIP_LABEL and row.glossy_slip_before >= 1]
    recovery = [_attempts_to_recovery(rows, block) for block in _GLOSSY_BLOCKS]
    overrides = [(row, other) for row, other in zip(rows, base, strict=True) if row.override]
    correct = sum(row.succeeded and not other.succeeded for row, other in overrides)
    harmful = sum(other.succeeded and not row.succeeded for row, other in overrides)
    vetoed = sum(other.succeeded for _, other in overrides)
    abstained = sum(row.fallback_reason not in (None, _NO_MEMORY_REASON) for row in rows)
    latency = [timing.latency_ms for timing in timings]
    write = [timing.write_ms for timing in timings]

    def memory_only(value: float | None) -> float | None:
        return value if uses_memory else None

    values: dict[str, float | None] = {
        "success_rate": _success(rows),
        "success_matte": _success(matte),
        "success_glossy": _success(glossy),
    }
    for block in (1, 2, 3, 4):
        values[f"success_block_{block}"] = _success([r for r in rows if r.block_index == block])
    return values | {
        "repeated_slips": float(len(repeated)),
        "repeated_slips_block_4": float(sum(row.block_index == 4 for row in repeated)),
        "glossy_failures": float(sum(not row.succeeded for row in glossy)),
        "attempts_to_recovery": _mean(position for position, _ in recovery),
        "recovery_censored_blocks": float(sum(censored for _, censored in recovery)),
        "return_mean": _mean(row.return_value for row in rows),
        "return_matte": _mean(row.return_value for row in matte),
        "return_glossy": _mean(row.return_value for row in glossy),
        "steps_matte": _mean(row.steps for row in matte),
        "override_rate": memory_only(_ratio(len(overrides), len(rows))),
        "correct_override_rate": _ratio(correct, len(overrides)),
        "harmful_override_rate": _ratio(harmful, len(overrides)),
        "false_veto_rate": memory_only(_ratio(vetoed, sum(row.succeeded for row in base))),
        "abstention_rate": memory_only(_ratio(abstained, len(rows))),
        "retrieval_precision": _ratio(
            sum(row.relevant_n for row in rows), sum(row.evidence_n for row in rows)
        ),
        "failure_recall": _ratio(
            sum(row.failure_hits for row in rows), sum(row.failure_possible for row in rows)
        ),
        "success_recall": _ratio(
            sum(row.success_hits for row in rows), sum(row.success_possible for row in rows)
        ),
        "evidence_count": memory_only(_mean(row.evidence_count for row in rows)),
        "evidence_weight": memory_only(_mean(row.evidence_weight for row in rows)),
        "filled_weight": memory_only(_mean(row.filled_weight for row in rows)),
        "rerank_p50_ms": percentile(latency, 50),
        "rerank_p95_ms": percentile(latency, 95),
        "write_p50_ms": percentile(write, 50),
        "write_p95_ms": percentile(write, 95),
        "storage_bytes": float(run.database_bytes + run.trajectory_bytes),
        "audit_completeness": _ratio(run.audits_ok, run.decisions),
    }


def percentile(values: Sequence[float], q: float) -> float:
    """The linearly interpolated percentile."""
    return float(np.percentile(values, q, method="linear"))


def interval(values: Sequence[float | None], *, resamples: int, seed: int) -> Interval:
    """The mean and 95% percentile bootstrap interval of the defined values."""
    defined = [value for value in values if value is not None]
    count = len(defined)
    if count == 0:
        return Interval(0, None, None, None, False)
    if count == 1:
        return Interval(1, defined[0], None, None, False)
    if len(set(defined)) == 1:
        return Interval(count, defined[0], defined[0], defined[0], True)
    array = np.array(defined, dtype=np.float64)
    drawn = np.random.default_rng(seed).integers(0, count, size=(resamples, count))
    low, high = np.percentile(array[drawn].mean(axis=1), [2.5, 97.5], method="linear")
    return Interval(count, float(array.mean()), float(low), float(high), False)


def paired_differences(
    first: Sequence[float | None], second: Sequence[float | None]
) -> list[float | None]:
    """First minus second per seed, None where either side is undefined.

    Raises:
        ValidationError: if the sides hold different numbers of seeds.
    """
    if len(first) != len(second):
        raise ValidationError(f"{len(first)} seeds cannot be paired with {len(second)}")
    return [None if a is None or b is None else a - b for a, b in zip(first, second, strict=True)]


def paired_interval(
    first: Sequence[float | None], second: Sequence[float | None], *, resamples: int, seed: int
) -> Interval:
    """The interval of first minus second over the seeds where both are defined."""
    return interval(paired_differences(first, second), resamples=resamples, seed=seed)


def _by_index(rows: Sequence[AttemptRow]) -> list[AttemptRow]:
    return sorted(rows, key=lambda row: row.index)


def _check_pairs(
    rows: Sequence[AttemptRow],
    base: Sequence[AttemptRow],
    timings: Sequence[TimingRow],
    run: RunRow,
) -> None:
    if not rows:
        raise ValidationError("a run needs at least one attempt")
    identity = (run.track, run.condition, run.seed)
    owners = {(row.track, row.condition, row.seed) for row in rows}
    owners |= {(timing.track, timing.condition, timing.seed) for timing in timings}
    if owners != {identity}:
        raise ValidationError(f"rows of {sorted(owners)} do not all belong to run {identity}")
    keys, base_keys = (
        [(row.seed, row.index, row.condition_key) for row in side] for side in (rows, base)
    )
    if keys != base_keys or len({index for _, index, _ in keys}) != len(keys):
        raise ValidationError(f"the attempts of {identity} do not pair with the base run")
    if sorted(timing.index for timing in timings) != [row.index for row in rows]:
        raise ValidationError(f"the timings of {identity} do not fit its attempts")


def _attempts_to_recovery(rows: Sequence[AttemptRow], block: int) -> tuple[int, bool]:
    """0-based position of the block's first success, or its length and True without one."""
    results = [row.succeeded for row in rows if row.block_index == block]
    return (results.index(True), False) if True in results else (len(results), True)


def _success(rows: Sequence[AttemptRow]) -> float | None:
    return _ratio(sum(row.succeeded for row in rows), len(rows))


def _ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _mean(values: Iterable[float]) -> float | None:
    collected = list(values)
    return math.fsum(collected) / len(collected) if collected else None
