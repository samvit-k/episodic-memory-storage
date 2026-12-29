"""Checklist 5.2: balanced calibration, its coverage check, and the finish rule."""

import dataclasses
from collections import Counter
from typing import Any

import pytest
from lift_helpers import FAMILIES, GRASPS, PURE_SEEDS, SEED, expected_plan

from episodic_memory import ValidationError
from episodic_memory.policies.calibration import (
    ATTEMPTS_PER_CELL,
    FINISHES,
    CalibrationCoverageError,
    coverage,
    plan_calibration,
    require_coverage,
)
from episodic_memory.policies.finish_rule import choose_by_finish

FULL = {(finish, family): 8 for finish in ("matte", "glossy") for family in FAMILIES}


def as_tuples(choices: Any) -> list[tuple[str, str, str]]:
    return [(c.finish, c.family, c.candidate_id) for c in choices]


def test_constants_are_the_locked_ones() -> None:
    assert ATTEMPTS_PER_CELL == 8  # Decision 3
    assert FINISHES == ("matte", "glossy")


@pytest.mark.parametrize("seed", PURE_SEEDS)
def test_plan_is_balanced_and_in_the_stated_order(seed: int) -> None:
    plan = as_tuples(plan_calibration(seed, GRASPS))
    assert len(plan) == 64
    assert Counter((finish, family) for finish, family, _ in plan) == FULL
    for (_, candidate_id), count in Counter((f, c) for f, _, c in plan).items():
        # 8 = 3 + 3 + 2 over the variants in rank order
        assert count == (2 if candidate_id.endswith("_2") else 3), candidate_id
    assert plan == expected_plan(seed)


def test_plan_is_seeded() -> None:
    assert plan_calibration(SEED, GRASPS) == plan_calibration(SEED, GRASPS)
    assert len({tuple(as_tuples(plan_calibration(s, GRASPS))) for s in PURE_SEEDS}) == 10


def test_families_keep_input_order_and_variants_rank_order() -> None:
    # Reversed input: cautious cells come first, but within a family rank decides, not position.
    import numpy as np

    cells = [
        (finish, family, f"{family}_{variant}")
        for finish in ("matte", "glossy")
        for family in ("cautious", "yaw", "offset", "standard")
        for variant in (0, 1, 2, 0, 1, 2, 0, 1)
    ]
    order = np.random.default_rng([SEED, 11]).permutation(64)
    assert as_tuples(plan_calibration(SEED, GRASPS[::-1])) == [cells[k] for k in order]


def test_every_family_gets_eight_attempts_whatever_its_variant_count() -> None:
    # standard has one variant left, cautious two: 8 and 4 + 4.
    kept = [g for g in GRASPS if g.candidate_id not in ("standard_1", "standard_2", "cautious_2")]
    plan = as_tuples(plan_calibration(SEED, kept))
    assert Counter((finish, family) for finish, family, _ in plan) == FULL
    counts = Counter(candidate_id for _, _, candidate_id in plan)
    assert (counts["standard_0"], counts["cautious_0"], counts["cautious_1"]) == (16, 8, 8)


def test_plan_rejects_invalid_input() -> None:
    with pytest.raises(ValidationError):
        plan_calibration(SEED, ())
    bad: list[Any] = [-1, True, 1060.0, "1060", None]
    for seed in bad:
        with pytest.raises(ValidationError):
            plan_calibration(seed, GRASPS)


def test_coverage_counts_executed_pairs() -> None:
    executed = [("matte", "yaw"), ("glossy", "yaw"), ("matte", "yaw")]
    counts = coverage(iter(executed))
    assert (counts["matte", "yaw"], counts["glossy", "yaw"]) == (2, 1)
    assert sum(counts.values()) == 3
    plan = plan_calibration(SEED, GRASPS)
    assert coverage((c.finish, c.family) for c in plan) == FULL


def test_coverage_passes_at_eight_and_above() -> None:
    require_coverage(FULL, FAMILIES)
    require_coverage(FULL | {("matte", "yaw"): 9}, FAMILIES)
    require_coverage({cell: 2 for cell in FULL}, FAMILIES, minimum=2)


@pytest.mark.parametrize("cell", list(FULL))
def test_a_short_or_missing_cell_fails_and_is_named(cell: tuple[str, str]) -> None:
    missing = {key: count for key, count in FULL.items() if key != cell}
    for counts, shown in ((FULL | {cell: 7}, "7"), (missing, "0")):
        with pytest.raises(CalibrationCoverageError) as caught:
            require_coverage(counts, FAMILIES)
        message = str(caught.value)
        assert all(part in message for part in (*cell, shown)), message


def test_every_short_cell_is_named_with_its_count() -> None:
    counts = FULL | {("matte", "offset"): 5, ("glossy", "cautious"): 3}
    with pytest.raises(CalibrationCoverageError) as caught:
        require_coverage(counts, FAMILIES)
    for part in ("matte", "offset", "5", "glossy", "cautious", "3"):
        assert part in str(caught.value)
    with pytest.raises(CalibrationCoverageError) as caught:
        require_coverage({}, FAMILIES)
    assert all(part in str(caught.value) for part in (*FAMILIES, "matte", "glossy"))


def test_a_large_surplus_does_not_hide_a_short_cell() -> None:
    counts = {cell: 100 for cell in FULL} | {("glossy", "cautious"): 7}
    with pytest.raises(CalibrationCoverageError):
        require_coverage(counts, FAMILIES)


def test_coverage_error_is_not_a_validation_error() -> None:
    assert issubclass(CalibrationCoverageError, RuntimeError)
    assert not issubclass(CalibrationCoverageError, ValidationError)


def test_finish_rule_picks_the_best_ranked_grasp_for_the_finish() -> None:
    for candidates in (GRASPS, GRASPS[::-1]):  # rank decides, not position
        assert choose_by_finish("matte", candidates) == "standard_0"
        assert choose_by_finish("glossy", candidates) == "cautious_0"
    # The base rank decides, not the ID.
    swapped = [
        dataclasses.replace(g, base_rank={10: 11, 11: 10}.get(g.base_rank, g.base_rank))
        for g in GRASPS
    ]
    assert choose_by_finish("glossy", swapped) == "cautious_1"


def test_finish_rule_errors() -> None:
    for finish in ("", "Glossy", "satin"):
        with pytest.raises(ValidationError):
            choose_by_finish(finish, GRASPS)
    not_cautious = [g for g in GRASPS if g.family != "cautious"]
    with pytest.raises(ValidationError):
        choose_by_finish("glossy", not_cautious)
    assert choose_by_finish("matte", not_cautious) == "standard_0"
    for finish in ("matte", "glossy"):
        with pytest.raises(ValidationError):
            choose_by_finish(finish, ())
