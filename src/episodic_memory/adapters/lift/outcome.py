"""Outcome label and return of an executed attempt."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np

from episodic_memory.adapters.lift.executor import (
    ATTEMPT_STEP_LIMIT,
    SUCCESS_HEIGHT_M,
    EndReason,
    Phase,
    Trajectory,
)


class OutcomeLabel(StrEnum):
    SUCCESS = "success"
    MISSED_GRASP = "missed_grasp"
    SLIP_DURING_LIFT = "slip_during_lift"
    DROP_AFTER_LIFT = "drop_after_lift"
    COLLISION = "collision"
    TIMEOUT = "timeout"


_TIMEOUTS: Final = frozenset(
    {
        EndReason.PREGRASP_TIMEOUT,
        EndReason.ALIGN_TIMEOUT,
        EndReason.DESCEND_TIMEOUT,
        EndReason.LIFT_TIMEOUT,
    }
)
# Frozen in docs/plans/v1-plan.md.
_PENALTY: Final = {
    OutcomeLabel.SUCCESS: 0.0,
    OutcomeLabel.SLIP_DURING_LIFT: 0.10,
    OutcomeLabel.DROP_AFTER_LIFT: 0.20,
    OutcomeLabel.MISSED_GRASP: 0.10,
    OutcomeLabel.COLLISION: 0.10,
    OutcomeLabel.TIMEOUT: 0.10,
}


@dataclass(frozen=True, slots=True)
class AttemptOutcome:
    """Label, return and the measurements behind them."""

    label: OutcomeLabel
    grasp_established: bool
    return_value: float  # raw, not clipped
    max_cube_height_m: float  # above the table
    hold_steps: int  # HOLD rows executed
    steps: int


def label_attempt(trajectory: Trajectory) -> AttemptOutcome:
    """Label an attempt and compute its return.

    Raises:
        ValueError: if the trajectory fits no label.
    """
    hold_steps = trajectory.phase.count(Phase.HOLD)
    grasped = _grasp_established(trajectory)
    label = _label(trajectory, grasped, hold_steps)
    max_height = float(trajectory.cube_height_m.max())
    steps = len(trajectory.phase)

    height = float(np.clip(max_height / SUCCESS_HEIGHT_M, 0.0, 1.0))
    time = min(steps / ATTEMPT_STEP_LIMIT, 1.0)
    success = 0.95 if label is OutcomeLabel.SUCCESS else 0.0
    return AttemptOutcome(
        label=label,
        grasp_established=grasped,
        return_value=success + 0.05 * height - 0.05 * time - _PENALTY[label],
        max_cube_height_m=max_height,
        hold_steps=hold_steps,
        steps=steps,
    )


def _label(trajectory: Trajectory, grasped: bool, hold_steps: int) -> OutcomeLabel:
    if trajectory.collision.any():
        return OutcomeLabel.COLLISION
    held = np.array([phase is Phase.HOLD for phase in trajectory.phase])
    if (
        grasped
        and hold_steps == trajectory.params.hold_steps
        and (trajectory.cube_height_m[held] > SUCCESS_HEIGHT_M).all()
        and trajectory.left_contact[-1]
        and trajectory.right_contact[-1]
    ):
        return OutcomeLabel.SUCCESS
    if trajectory.end_reason in _TIMEOUTS:
        return OutcomeLabel.TIMEOUT
    if not grasped:
        return OutcomeLabel.MISSED_GRASP
    if hold_steps:
        return OutcomeLabel.DROP_AFTER_LIFT
    if Phase.LIFT in trajectory.phase:
        return OutcomeLabel.SLIP_DURING_LIFT
    raise ValueError(f"no label fits an attempt that ended with {trajectory.end_reason}")


def _grasp_established(trajectory: Trajectory) -> bool:
    dwell = [row for row, phase in enumerate(trajectory.phase) if phase is Phase.DWELL]
    if len(dwell) != trajectory.params.close_dwell_steps:
        return False
    return bool(trajectory.left_contact[dwell[-1]] and trajectory.right_contact[dwell[-1]])
