"""Checklist 3.3: the scripted proposer and base ranker.

Expected values are the tables in the unpublished M3 specification and the frozen base scores in
docs/plans/v1-plan.md.
"""

import dataclasses
import inspect
import math
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from episodic_memory.policies.scripted_grasp import (
    CANDIDATE_SET_VERSION,
    GraspCandidate,
    GraspParams,
    GraspSetting,
    propose,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "m3_sweep.toml"

# name: (standard lift speed, standard dwell, cautious lift speed, cautious dwell)
SETTINGS = {
    "A": (0.04, 4, 0.010, 12),
    "B": (0.05, 2, 0.0075, 15),
    "C": (0.03, 6, 0.010, 12),
}

# In rank order: id, offset x, offset y, yaw, approach height, speeds, base score.
TABLE = [
    ("standard_0", 0.0, 0.0, 0.0, 0.10, "standard", 1.00),
    ("standard_1", 0.0, 0.0, 0.0, 0.08, "standard", 0.99),
    ("standard_2", 0.0, 0.0, 0.0, 0.12, "standard", 0.98),
    ("offset_0", 0.008, 0.0, 0.0, 0.10, "standard", 0.75),
    ("offset_1", -0.008, 0.0, 0.0, 0.10, "standard", 0.74),
    ("offset_2", 0.0, 0.008, 0.0, 0.10, "standard", 0.73),
    ("yaw_0", 0.0, 0.0, 0.15, 0.10, "standard", 0.70),
    ("yaw_1", 0.0, 0.0, -0.15, 0.10, "standard", 0.69),
    ("yaw_2", 0.0, 0.0, 0.30, 0.10, "standard", 0.68),
    ("cautious_0", 0.0, 0.0, 0.0, 0.10, "cautious", 0.65),
    ("cautious_1", 0.0, 0.0, 0.0, 0.08, "cautious", 0.64),
    ("cautious_2", 0.0, 0.0, 0.0, 0.12, "cautious", 0.63),
]

VALID: dict[str, Any] = {
    "offset_x_m": 0.0,
    "offset_y_m": 0.0,
    "yaw_rad": 0.0,
    "approach_height_m": 0.10,
    "descend_speed_m": 0.04,
    "close_dwell_steps": 4,
    "lift_speed_m": 0.04,
    "lift_height_m": 0.06,
    "hold_steps": 20,
}


def setting(name: str) -> GraspSetting:
    return GraspSetting(name, *SETTINGS[name])


def expected_candidates(name: str) -> tuple[GraspCandidate, ...]:
    standard_speed, standard_dwell, cautious_speed, cautious_dwell = SETTINGS[name]
    speeds = {
        "standard": (standard_speed, standard_dwell),
        "cautious": (cautious_speed, cautious_dwell),
    }
    candidates = []
    for rank, (candidate_id, x, y, yaw, approach, kind, score) in enumerate(TABLE, start=1):
        family, variant = candidate_id.split("_")
        speed, dwell = speeds[kind]
        params = GraspParams(x, y, yaw, approach, 0.04, dwell, speed, 0.06, 20)
        candidates.append(
            GraspCandidate(candidate_id, family, int(variant), params, score, rank)  # type: ignore[arg-type]
        )
    return tuple(candidates)


@pytest.mark.parametrize("name", SETTINGS)
def test_candidates_equal_the_frozen_table(name: str) -> None:
    actual = propose(setting(name))
    assert isinstance(actual, tuple)
    assert actual == expected_candidates(name)


@pytest.mark.parametrize("name", SETTINGS)
def test_twelve_distinct_candidates_three_per_family(name: str) -> None:
    candidates = propose(setting(name))
    assert len(candidates) == 12
    assert len({c.candidate_id for c in candidates}) == 12
    assert len({c.params for c in candidates}) == 12
    families = [c.family for c in candidates]
    assert {f: families.count(f) for f in families} == {
        "standard": 3,
        "offset": 3,
        "yaw": 3,
        "cautious": 3,
    }


def test_ranks_follow_scores() -> None:
    candidates = propose(setting("A"))
    assert [c.base_rank for c in candidates] == list(range(1, 13))
    scores = [c.base_score for c in candidates]
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == 12
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_scores_do_not_depend_on_the_setting() -> None:
    tables = [
        [(c.candidate_id, c.base_score, c.base_rank) for c in propose(setting(n))] for n in "ABC"
    ]
    assert tables[0] == tables[1] == tables[2]


def test_propose_takes_only_the_setting() -> None:
    """With no context argument, finish and past failures cannot reach the base ranker."""
    assert list(inspect.signature(propose).parameters) == ["setting"]
    assert [f.name for f in dataclasses.fields(GraspSetting)] == [
        "name",
        "standard_lift_speed_m",
        "standard_dwell_steps",
        "cautious_lift_speed_m",
        "cautious_dwell_steps",
    ]


def test_propose_is_repeatable() -> None:
    first = propose(setting("A"))
    propose(setting("B"))  # a call in between must leave nothing behind
    assert propose(setting("A")) == first


def test_parameters_are_the_nine_of_the_design() -> None:
    """Exact names, so a gripper firmness or closure target cannot appear."""
    assert [f.name for f in dataclasses.fields(GraspParams)] == list(VALID)


def test_candidates_are_immutable() -> None:
    candidate = propose(setting("A"))[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        candidate.base_score = 0.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        candidate.params.lift_speed_m = 0.01  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("offset_x_m", 0.015),
        ("offset_x_m", -0.015),
        ("offset_y_m", 0.015),
        ("offset_y_m", -0.015),
        ("yaw_rad", math.pi / 4),
        ("yaw_rad", -math.pi / 4),
        ("approach_height_m", 0.05),
        ("approach_height_m", 0.15),
        ("descend_speed_m", 0.05),
        ("descend_speed_m", 1e-6),
        ("lift_speed_m", 0.05),
        ("lift_speed_m", 1e-6),
        ("close_dwell_steps", 1),
        ("close_dwell_steps", 30),
        ("lift_height_m", 0.03),
        ("lift_height_m", 0.15),
        ("hold_steps", 1),
        ("hold_steps", 20),
    ],
)
def test_parameter_limits_are_accepted(field: str, value: float) -> None:
    assert getattr(GraspParams(**{**VALID, field: value}), field) == value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("offset_x_m", 0.0151),
        ("offset_x_m", -0.0151),
        ("offset_y_m", 0.0151),
        ("offset_y_m", -0.0151),
        ("yaw_rad", math.pi / 4 + 1e-6),
        ("yaw_rad", -math.pi / 4 - 1e-6),
        ("approach_height_m", 0.0499),
        ("approach_height_m", 0.1501),
        ("descend_speed_m", 0.0),
        ("descend_speed_m", -0.01),
        ("descend_speed_m", 0.0501),
        ("lift_speed_m", 0.0),
        ("lift_speed_m", -0.01),
        ("lift_speed_m", 0.0501),
        ("close_dwell_steps", 0),
        ("close_dwell_steps", 31),
        ("close_dwell_steps", 4.0),
        ("close_dwell_steps", 4.5),
        ("lift_height_m", 0.0299),
        ("lift_height_m", 0.1501),
        ("hold_steps", 0),
        ("hold_steps", 21),
        ("hold_steps", 20.0),
    ],
)
def test_parameters_outside_the_limits_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        GraspParams(**{**VALID, field: value})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", VALID)
def test_non_finite_parameters_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        GraspParams(**{**VALID, field: value})


def test_invalid_setting_is_rejected() -> None:
    with pytest.raises(ValueError):
        propose(GraspSetting("too fast", 0.06, 4, 0.010, 12))


def test_policies_do_not_load_the_simulator_or_the_adapters() -> None:
    code = (
        "import sys, episodic_memory.policies.scripted_grasp; "
        "bad = [m for m in sys.modules if m.split('.')[0] in ('robosuite', 'mujoco') "
        "or m.startswith('episodic_memory.adapters')]; "
        "assert not bad, bad"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_propose_reproduces_the_declared_sweep() -> None:
    config = tomllib.loads(CONFIG.read_text())
    assert config["candidate_set_version"] == CANDIDATE_SET_VERSION == "lift-grasp-1"
    declared = {entry["name"]: entry for entry in config["grasp_setting"]}
    assert list(declared) == list(SETTINGS)
    for name, entry in declared.items():
        candidates = {c.candidate_id: c.params for c in propose(GraspSetting(**entry))}
        assert tuple(candidates.values()) == tuple(c.params for c in expected_candidates(name))
        for candidate_id in config["candidates"]:
            family = candidate_id.split("_")[0]
            assert dataclasses.asdict(candidates[candidate_id]) == {
                "offset_x_m": 0.0,
                "offset_y_m": 0.0,
                "yaw_rad": 0.0,
                "lift_speed_m": entry[f"{family}_lift_speed_m"],
                "close_dwell_steps": entry[f"{family}_dwell_steps"],
                **config["common"],
            }
