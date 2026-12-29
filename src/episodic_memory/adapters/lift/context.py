"""Builds the agent's context from a Lift observation, without any hidden value."""

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA
from episodic_memory.core.errors import ValidationError
from episodic_memory.core.types import Context
from episodic_memory.policies.calibration import FINISHES


def build_context(
    observation: Mapping[str, NDArray[np.float64]], finish: str, earlier_outcomes: Sequence[str]
) -> Context:
    """The context of the attempt that is about to start.

    `earlier_outcomes` holds every earlier label of the run, oldest first. Only the last ones that
    the feature schema counts are kept. Cube z is left out because it reveals the hidden size.

    Raises:
        ValidationError: if the finish is unknown, or a needed observation is missing, has the
            wrong shape or is not finite.
    """
    if finish not in FINISHES:
        raise ValidationError(f"finish must be one of {FINISHES}, got {finish!r}")
    cube_x, cube_y, _ = _read(observation, "cube_pos", 3)
    x, y, z, w = _read(observation, "cube_quat", 4)
    gripper_x, gripper_y, gripper_z = _read(observation, "robot0_eef_pos", 3)
    left, right = _read(observation, "robot0_gripper_qpos", 2)
    yaw = math.atan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z))
    return Context(
        numeric={
            "cube_x_m": cube_x,
            "cube_y_m": cube_y,
            "gripper_x_m": gripper_x,
            "gripper_y_m": gripper_y,
            "gripper_z_m": gripper_z,
            "rel_x_m": cube_x - gripper_x,
            "rel_y_m": cube_y - gripper_y,
            "cube_yaw_sin": math.sin(yaw),
            "cube_yaw_cos": math.cos(yaw),
            "gripper_width_m": left - right,
        },
        categorical={"finish": finish},
        recent_outcomes=tuple(earlier_outcomes)[-LIFT_FEATURE_SCHEMA.history_length :],
    )


def _read(observation: Mapping[str, NDArray[np.float64]], key: str, length: int) -> list[float]:
    if key not in observation:
        raise ValidationError(f"the observation lacks {key!r}")
    value = observation[key]
    if np.shape(value) != (length,):
        raise ValidationError(f"{key} must have shape ({length},), got {np.shape(value)}")
    if not np.isfinite(value).all():
        raise ValidationError(f"{key} must be finite, got {value}")
    return [float(component) for component in value]
