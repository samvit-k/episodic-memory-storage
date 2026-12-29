"""Checklist 3.2: outcome labels and return.

The fixtures were written by hand from the label rules in the unpublished M3 specification and the
frozen return in docs/plans/v1-plan.md:

raw = 0.95*success + 0.05*height - 0.05*time - 0.10*slip - 0.20*drop - 0.10*miss
"""

import dataclasses
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from episodic_memory.adapters.lift.executor import (
    ATTEMPT_STEP_LIMIT,
    SUCCESS_HEIGHT_M,
    EndReason,
    Phase,
    Trajectory,
)
from episodic_memory.adapters.lift.outcome import AttemptOutcome, OutcomeLabel, label_attempt
from episodic_memory.policies.scripted_grasp import GraspParams

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "outcome").glob("*.json"))
LABELS = {
    "success",
    "missed_grasp",
    "slip_during_lift",
    "drop_after_lift",
    "collision",
    "timeout",
}
TABLE_HEIGHT_M = 0.8
REST_M = 0.022

Fixture = dict[str, Any]


def load(name: str) -> Fixture:
    path = Path(__file__).parent / "fixtures" / "outcome" / f"{name}.json"
    loaded = json.loads(path.read_text())
    assert isinstance(loaded, dict)
    return loaded


def segment(
    phase: str,
    steps: int,
    height: float = REST_M,
    *,
    left: bool = False,
    right: bool = False,
    collision: bool = False,
) -> Fixture:
    return {
        "phase": phase,
        "steps": steps,
        "left": left,
        "right": right,
        "collision": collision,
        "height_start_m": height,
        "height_end_m": height,
    }


def build(fixture: Fixture) -> Trajectory:
    """Expand the segments to rows. Columns the labels do not use hold plausible constants."""
    segments = fixture["segments"]
    counts = [s["steps"] for s in segments]
    rows = sum(counts)

    def column(key: str) -> Any:
        return np.repeat(np.array([s[key] for s in segments], dtype=np.bool_), counts)

    height = np.concatenate(
        [np.linspace(s["height_start_m"], s["height_end_m"], s["steps"]) for s in segments]
    )
    phases = tuple(Phase(s["phase"]) for s in segments for _ in range(s["steps"]))
    closed = np.array([p in (Phase.CLOSE, Phase.DWELL, Phase.LIFT, Phase.HOLD) for p in phases])
    cube = np.zeros((rows, 3))
    cube[:, 2] = TABLE_HEIGHT_M + height
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (rows, 1))
    action = np.zeros((rows, 7))
    action[:, 6] = np.where(closed, 1.0, -1.0)
    end_reason = EndReason(fixture["end_reason"])
    return Trajectory(
        phase=phases,
        desired_pos_m=cube.copy(),
        eef_pos_m=cube.copy(),
        cube_pos_m=cube,
        desired_quat=quat,
        eef_quat=quat.copy(),
        action=action,
        left_contact=column("left"),
        right_contact=column("right"),
        collision=column("collision"),
        cube_height_m=height,
        gripper_width_m=np.where(closed, 0.042, 0.08),
        params=GraspParams(**fixture["params"]),
        final_phase=Phase.DONE if end_reason is EndReason.COMPLETED else Phase.FAILED,
        end_reason=end_reason,
    )


def label(fixture: Fixture) -> AttemptOutcome:
    return label_attempt(build(fixture))


def test_constants() -> None:
    assert (SUCCESS_HEIGHT_M, ATTEMPT_STEP_LIMIT) == (0.04, 500)
    assert {member.value for member in OutcomeLabel} == LABELS


def test_every_label_has_at_least_two_fixtures() -> None:
    counts = Counter(json.loads(path.read_text())["expected_label"] for path in FIXTURES)
    assert set(counts) == LABELS
    assert min(counts.values()) >= 2


@pytest.mark.parametrize("path", FIXTURES, ids=lambda path: path.stem)
def test_label_matches_the_hand_label(path: Path) -> None:
    fixture = load(path.stem)
    outcome = label(fixture)
    assert outcome.label == OutcomeLabel(fixture["expected_label"]), fixture["reason"]
    assert outcome.grasp_established is fixture["expected_grasp_established"]
    assert outcome.return_value == pytest.approx(fixture["expected_return"], abs=1e-9)
    segments = fixture["segments"]
    assert outcome.steps == sum(s["steps"] for s in segments)
    assert outcome.hold_steps == sum(s["steps"] for s in segments if s["phase"] == "hold")
    highest = max(max(s["height_start_m"], s["height_end_m"]) for s in segments)
    assert outcome.max_cube_height_m == pytest.approx(highest, abs=1e-12)


@pytest.mark.parametrize("path", FIXTURES, ids=lambda path: path.stem)
def test_collision_wins_over_every_other_label(path: Path) -> None:
    """One collision row anywhere is enough, whatever the end reason says."""
    trajectory = build(load(path.stem))
    collision = np.zeros(len(trajectory.phase), dtype=np.bool_)
    collision[0] = True
    outcome = label_attempt(dataclasses.replace(trajectory, collision=collision))
    assert outcome.label == OutcomeLabel.COLLISION


@pytest.mark.parametrize("phase", ["pregrasp", "align", "descend"])
def test_timeout_wins_over_missed_grasp(phase: str) -> None:
    fixture = load("missed_grasp_no_contact")
    order = ["pregrasp", "align", "descend"]
    fixture["segments"] = [segment(p, 10) for p in order[: order.index(phase) + 1]]
    fixture["end_reason"] = f"{phase}_timeout"
    outcome = label(fixture)
    assert (outcome.label, outcome.grasp_established) == (OutcomeLabel.TIMEOUT, False)


@pytest.mark.parametrize("low_row", [0, 10, 19])
def test_a_hold_row_at_exactly_the_success_height_is_not_success(low_row: int) -> None:
    trajectory = build(load("success_standard"))
    height = trajectory.cube_height_m.copy()
    height[trajectory.phase.index(Phase.HOLD) + low_row] = 0.04
    outcome = label_attempt(dataclasses.replace(trajectory, cube_height_m=height))
    assert outcome.label == OutcomeLabel.DROP_AFTER_LIFT

    height[trajectory.phase.index(Phase.HOLD) + low_row] = np.nextafter(0.04, 1.0)
    outcome = label_attempt(dataclasses.replace(trajectory, cube_height_m=height))
    assert outcome.label == OutcomeLabel.SUCCESS


def test_a_hold_one_row_short_is_not_success() -> None:
    fixture = load("success_standard")
    fixture["segments"][-1]["steps"] = 19
    outcome = label(fixture)
    assert (outcome.label, outcome.hold_steps) == (OutcomeLabel.DROP_AFTER_LIFT, 19)


def test_a_dwell_one_row_short_does_not_establish_a_grasp() -> None:
    fixture = load("missed_grasp_right_lost_on_last_dwell_row")
    fixture["segments"] = fixture["segments"][:-1]  # 3 of 4 rows, all with both contacts
    outcome = label(fixture)
    assert (outcome.label, outcome.grasp_established) == (OutcomeLabel.MISSED_GRASP, False)


def test_contact_early_in_the_dwell_is_not_required() -> None:
    """Only the last DWELL row decides whether the grasp is established."""
    fixture = load("success_standard")
    segments = fixture["segments"]
    index = next(i for i, s in enumerate(segments) if s["phase"] == "dwell")
    segments[index : index + 1] = [
        segment("dwell", 3, left=True),
        segment("dwell", 1, left=True, right=True),
    ]
    outcome = label(fixture)
    assert (outcome.label, outcome.grasp_established) == (OutcomeLabel.SUCCESS, True)


@pytest.mark.parametrize(
    ("pregrasp_rows", "height", "expected"),
    [
        # 1+1+1+1+1+1+1 = 7 rows: 0.95 + 0.05 - 0.05*7/500 = 0.9993
        (1, 0.0401, 0.9993),
        # 494 + 6 = 500 rows: 0.95 + 0.05 - 0.05 = 0.95
        (494, 0.08, 0.95),
        # 1006 rows: time is clipped to 1, so the return stays 0.95
        (1000, 0.08, 0.95),
        # A height far above the threshold adds nothing: 7 rows again
        (1, 0.20, 0.9993),
    ],
)
def test_every_success_returns_between_095_and_1(
    pregrasp_rows: int, height: float, expected: float
) -> None:
    fixture = load("success_standard")
    fixture["params"] |= {"close_dwell_steps": 1, "hold_steps": 1}
    both = {"left": True, "right": True}
    fixture["segments"] = [
        segment("pregrasp", pregrasp_rows),
        segment("align", 1),
        segment("descend", 1),
        segment("close", 1, **both),
        segment("dwell", 1, **both),
        segment("lift", 1, height, **both),
        segment("hold", 1, height, **both),
    ]
    outcome = label(fixture)
    assert outcome.label == OutcomeLabel.SUCCESS
    assert outcome.return_value == pytest.approx(expected, abs=1e-9)
    assert 0.95 - 1e-12 <= outcome.return_value <= 1.0


def test_return_is_stored_raw() -> None:
    """Clipping to [0, 1] belongs to the critic, so a failure keeps its negative return."""
    for path in FIXTURES:
        fixture = load(path.stem)
        if fixture["expected_label"] != "success":
            assert label(fixture).return_value < 0


def test_a_negative_height_is_clipped_to_zero() -> None:
    fixture = load("timeout_in_pregrasp")
    fixture["segments"] = [segment("pregrasp", 80, -0.5)]
    # Height clips to 0: 0 - 0.05*80/500 - 0.10 = -0.108
    assert label(fixture).return_value == pytest.approx(-0.108, abs=1e-9)


def test_established_grasp_that_never_lifts_is_malformed() -> None:
    """Rule 7: no label fits a grasp that stops after DWELL without a timeout."""
    fixture = load("success_standard")
    fixture["segments"] = [s for s in fixture["segments"] if s["phase"] not in ("lift", "hold")]
    with pytest.raises(ValueError):
        label(fixture)


@pytest.mark.parametrize("field", ["left_contact", "right_contact", "collision", "cube_height_m"])
def test_a_column_of_the_wrong_length_is_malformed(field: str) -> None:
    trajectory = build(load("success_standard"))
    with pytest.raises(ValueError):
        label_attempt(dataclasses.replace(trajectory, **{field: getattr(trajectory, field)[:-1]}))


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_height_is_malformed(bad: float) -> None:
    trajectory = build(load("success_standard"))
    height = trajectory.cube_height_m.copy()
    height[5] = bad
    with pytest.raises(ValueError):
        label_attempt(dataclasses.replace(trajectory, cube_height_m=height))


def test_an_empty_trajectory_is_malformed() -> None:
    fixture = load("timeout_in_pregrasp")
    fixture["segments"][0]["steps"] = 0
    with pytest.raises(ValueError):
        label(fixture)
