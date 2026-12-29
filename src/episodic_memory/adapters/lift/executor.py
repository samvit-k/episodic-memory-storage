"""Closed-loop grasp executor: phase control, contact checks and trajectory files."""

import json
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import mujoco
import numpy as np
from numpy.typing import NDArray

from episodic_memory.adapters.lift.env import (
    ACTION_DIM,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    FloatArray,
    LiftEnv,
    Observation,
)
from episodic_memory.policies.scripted_grasp import GraspParams


class Phase(StrEnum):
    PREGRASP = "pregrasp"
    ALIGN = "align"
    DESCEND = "descend"
    CLOSE = "close"
    DWELL = "dwell"
    LIFT = "lift"
    HOLD = "hold"
    DONE = "done"
    FAILED = "failed"


class EndReason(StrEnum):
    COMPLETED = "completed"
    COLLISION = "collision"
    PREGRASP_TIMEOUT = "pregrasp_timeout"
    ALIGN_TIMEOUT = "align_timeout"
    DESCEND_TIMEOUT = "descend_timeout"
    LIFT_TIMEOUT = "lift_timeout"
    NO_GRASP = "no_grasp"
    CONTACT_LOST = "contact_lost"
    CUBE_NOT_RAISED = "cube_not_raised"


SUCCESS_HEIGHT_M: Final = 0.04  # cube centre above the table; success needs strictly more
LOST_CONTACT_STEPS: Final = 3
ATTEMPT_STEP_LIMIT: Final = 500  # the sum of all phase limits at the longest dwell and hold

_PREGRASP_STEPS: Final = 80
_ALIGN_STEPS: Final = 40
_DESCEND_STEPS: Final = 60
_CLOSE_STEPS: Final = 20
_LIFT_STEPS: Final = 250

_PREGRASP_TOLERANCE_M: Final = 0.005
_GRASP_TOLERANCE_M: Final = 0.003
_ROTATION_TOLERANCE_RAD: Final = 0.02
_OPEN_WIDTH_M: Final = 0.07

# Controller output at an action of 1.
_POSITION_SCALE_M: Final = 0.05
_ROTATION_SCALE_RAD: Final = 0.5

_FINGER_GEOMS: Final = (
    ("gripper0_right_finger1_pad_collision", "gripper0_right_finger1_collision"),
    ("gripper0_right_finger2_pad_collision", "gripper0_right_finger2_collision"),
)
_FLOAT_COLUMNS: Final = {
    "desired_pos_m": (3,),
    "eef_pos_m": (3,),
    "cube_pos_m": (3,),
    "desired_quat": (4,),
    "eef_quat": (4,),
    "action": (ACTION_DIM,),
    "cube_height_m": (),
    "gripper_width_m": (),
}
_BOOL_COLUMNS: Final = ("left_contact", "right_contact", "collision")


@dataclass(frozen=True, slots=True)
class Trajectory:
    """One attempt with N rows. Row k holds the state after action k.

    Positions are in the world frame. Quaternions are xyzw and describe the grip site. The desired
    pose is the target of the row's phase, not the clipped setpoint of a single step.

    Raises:
        ValueError: if it has no rows, or if columns, phases or end states are inconsistent.
    """

    phase: tuple[Phase, ...]  # the phase that sent action k
    desired_pos_m: FloatArray
    eef_pos_m: FloatArray
    cube_pos_m: FloatArray
    desired_quat: FloatArray
    eef_quat: FloatArray
    action: FloatArray
    left_contact: NDArray[np.bool_]
    right_contact: NDArray[np.bool_]
    collision: NDArray[np.bool_]
    cube_height_m: FloatArray  # above the table
    gripper_width_m: FloatArray
    params: GraspParams
    final_phase: Phase  # DONE or FAILED
    end_reason: EndReason

    def __post_init__(self) -> None:
        rows = len(self.phase)
        if rows == 0:
            raise ValueError("a trajectory needs at least one row")
        if not {Phase.DONE, Phase.FAILED}.isdisjoint(self.phase):
            raise ValueError("done and failed are final phases and cannot send actions")
        completed = self.end_reason is EndReason.COMPLETED
        if self.final_phase is not (Phase.DONE if completed else Phase.FAILED):
            raise ValueError(f"final phase {self.final_phase} contradicts {self.end_reason}")
        for name, width in _FLOAT_COLUMNS.items():
            column = getattr(self, name)
            if column.shape != (rows, *width):
                raise ValueError(f"{name} must have shape {(rows, *width)}, got {column.shape}")
            if not np.isfinite(column).all():
                raise ValueError(f"{name} must be finite")
        for name in _BOOL_COLUMNS:
            column = getattr(self, name)
            if column.shape != (rows,) or column.dtype != np.bool_:
                raise ValueError(
                    f"{name} must be {rows} booleans, got {column.dtype} {column.shape}"
                )


def execute(env: LiftEnv, observation: Observation, params: GraspParams) -> Trajectory:
    """Run one grasp attempt from the observation returned by the attempt's reset."""
    attempt = _Attempt(env, observation, params)
    try:
        attempt.run()
        reason = EndReason.COMPLETED
    except _AttemptEnded as ended:
        reason = ended.reason
    return attempt.trajectory(reason)


def save_trajectory(trajectory: Trajectory, path: Path) -> None:
    """Write the trajectory as NPZ. The file appears only once it is complete.

    Raises:
        OSError: if the parent directory is missing or the file cannot be written.
    """
    columns: dict[str, Any] = {
        name: getattr(trajectory, name) for name in (*_FLOAT_COLUMNS, *_BOOL_COLUMNS)
    }
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as file:
            np.savez_compressed(
                file,
                phase=np.array(trajectory.phase, dtype=np.str_),
                params=np.array(json.dumps(asdict(trajectory.params))),
                final_phase=np.array(str(trajectory.final_phase)),
                end_reason=np.array(str(trajectory.end_reason)),
                **columns,
            )
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_trajectory(path: Path) -> Trajectory:
    """Read a trajectory written by `save_trajectory`.

    Raises:
        OSError: if the file cannot be read.
        ValueError: if a field is missing or its content is invalid.
    """
    with np.load(path, allow_pickle=False) as stored:
        missing = {field.name for field in fields(Trajectory)} - set(stored.files)
        if missing:
            raise ValueError(f"{path} lacks trajectory fields {sorted(missing)}")
        columns = {name: stored[name] for name in (*_FLOAT_COLUMNS, *_BOOL_COLUMNS)}
        return Trajectory(
            phase=tuple(Phase(name) for name in stored["phase"].tolist()),
            params=GraspParams(**json.loads(stored["params"].item())),
            final_phase=Phase(stored["final_phase"].item()),
            end_reason=EndReason(stored["end_reason"].item()),
            **columns,
        )


class _AttemptEnded(Exception):
    """Ends an attempt early from inside a phase."""

    def __init__(self, reason: EndReason) -> None:
        super().__init__(reason)
        self.reason = reason


class _Attempt:
    """The state of one running attempt: fixed targets, last observation and logged rows."""

    def __init__(self, env: LiftEnv, observation: Observation, params: GraspParams) -> None:
        self.env = env
        self.observation = observation
        self.params = params
        self.phases: list[Phase] = []
        self.rows: list[dict[str, Any]] = []
        self.lost_contact_steps = 0
        self.contacts = _ContactReader(env)

        self.reset_quat = observation["robot0_eef_quat_site"]
        turn, closing_yaw = _closing_yaw(observation, params.yaw_rad)
        self.grasp_quat = _turn_about_z(self.reset_quat, turn)
        closing = np.array([math.cos(closing_yaw), math.sin(closing_yaw), 0.0])
        across = np.array([-math.sin(closing_yaw), math.cos(closing_yaw), 0.0])
        self.cube_centre = observation["cube_pos"]
        self.grasp_pos = self.cube_centre + params.offset_x_m * across + params.offset_y_m * closing

    def run(self) -> None:
        """Run every phase in order. Raises `_AttemptEnded` when one fails."""
        params, grasp = self.params, self.grasp_pos
        above = np.array([0.0, 0.0, params.approach_height_m])
        self._until(
            lambda: self._servo(
                Phase.PREGRASP, self.cube_centre + above, self.reset_quat, GRIPPER_OPEN
            ),
            lambda: (
                self._distance(self.cube_centre + above) <= _PREGRASP_TOLERANCE_M
                and self._gripper_width() > _OPEN_WIDTH_M
            ),
            _PREGRASP_STEPS,
            EndReason.PREGRASP_TIMEOUT,
        )
        self._until(
            lambda: self._servo(Phase.ALIGN, grasp + above, self.grasp_quat, GRIPPER_OPEN),
            lambda: (
                self._distance(grasp + above) <= _GRASP_TOLERANCE_M
                and self._rotation_error() <= _ROTATION_TOLERANCE_RAD
            ),
            _ALIGN_STEPS,
            EndReason.ALIGN_TIMEOUT,
        )
        self._until(
            self._descend,
            lambda: self._distance(grasp) <= _GRASP_TOLERANCE_M,
            _DESCEND_STEPS,
            EndReason.DESCEND_TIMEOUT,
        )
        self._until(
            lambda: self._servo(Phase.CLOSE, grasp, self.grasp_quat, GRIPPER_CLOSE),
            self._both_contacts,
            _CLOSE_STEPS,
            EndReason.NO_GRASP,
        )
        for _ in range(params.close_dwell_steps):
            self._servo(Phase.DWELL, grasp, self.grasp_quat, GRIPPER_CLOSE)
        if not self._both_contacts():
            raise _AttemptEnded(EndReason.NO_GRASP)

        lifted = grasp + [0.0, 0.0, params.lift_height_m]
        self._until(
            lambda: self._lift(lifted),
            lambda: bool(self.observation["robot0_eef_pos"][2] >= lifted[2]),
            _LIFT_STEPS,
            EndReason.LIFT_TIMEOUT,
        )
        self._require_raised()
        for _ in range(params.hold_steps):
            self._servo(Phase.HOLD, lifted, self.grasp_quat, GRIPPER_CLOSE)
            self._require_grip()
            self._require_raised()

    def trajectory(self, reason: EndReason) -> Trajectory:
        completed = reason is EndReason.COMPLETED
        return Trajectory(
            phase=tuple(self.phases),
            params=self.params,
            final_phase=Phase.DONE if completed else Phase.FAILED,
            end_reason=reason,
            **{name: np.array([row[name] for row in self.rows]) for name in self.rows[0]},
        )

    def _until(
        self,
        step: Callable[[], None],
        arrived: Callable[[], bool],
        limit: int,
        timeout: EndReason,
    ) -> None:
        for _ in range(limit):
            step()
            if arrived():
                return
        raise _AttemptEnded(timeout)

    def _servo(self, phase: Phase, target: FloatArray, quat: FloatArray, gripper: float) -> None:
        delta = target - self.observation["robot0_eef_pos"]
        self._step(phase, target, quat, delta, gripper)

    def _descend(self) -> None:
        delta = self.grasp_pos - self.observation["robot0_eef_pos"]
        delta[2] = -min(self.params.descend_speed_m, -delta[2])
        self._step(Phase.DESCEND, self.grasp_pos, self.grasp_quat, delta, GRIPPER_OPEN)

    def _lift(self, lifted: FloatArray) -> None:
        delta = lifted - self.observation["robot0_eef_pos"]
        # Constant to the end: a delta that shrinks near the target stalls under the load.
        delta[2] = self.params.lift_speed_m
        self._step(Phase.LIFT, lifted, self.grasp_quat, delta, GRIPPER_CLOSE)
        self._require_grip()

    def _step(
        self,
        phase: Phase,
        target: FloatArray,
        quat: FloatArray,
        delta: FloatArray,
        gripper: float,
    ) -> None:
        """Send one action, log the state after it, and end the attempt on a collision."""
        turn = _rotation_vector(quat, self.observation["robot0_eef_quat_site"])
        action = np.empty(ACTION_DIM)
        action[:3] = np.clip(delta / _POSITION_SCALE_M, -1.0, 1.0)
        action[3:6] = np.clip(turn / _ROTATION_SCALE_RAD, -1.0, 1.0)
        action[6] = gripper
        self.observation = self.env.step(action)

        gripper_open = phase in (Phase.PREGRASP, Phase.ALIGN, Phase.DESCEND)
        left, right, collision = self.contacts.read(fingers_may_touch=not gripper_open)
        self.phases.append(phase)
        self.rows.append(
            {
                "desired_pos_m": target,
                "eef_pos_m": self.observation["robot0_eef_pos"],
                "cube_pos_m": self.observation["cube_pos"],
                "desired_quat": quat,
                "eef_quat": self.observation["robot0_eef_quat_site"],
                "action": action,
                "left_contact": left,
                "right_contact": right,
                "collision": collision,
                "cube_height_m": self.observation["cube_pos"][2] - self.env.table_height_m,
                "gripper_width_m": self._gripper_width(),
            }
        )
        if collision:
            raise _AttemptEnded(EndReason.COLLISION)

    def _require_grip(self) -> None:
        self.lost_contact_steps = 0 if self._both_contacts() else self.lost_contact_steps + 1
        if self.lost_contact_steps >= LOST_CONTACT_STEPS:
            raise _AttemptEnded(EndReason.CONTACT_LOST)

    def _require_raised(self) -> None:
        if self.rows[-1]["cube_height_m"] <= SUCCESS_HEIGHT_M:
            raise _AttemptEnded(EndReason.CUBE_NOT_RAISED)

    def _both_contacts(self) -> bool:
        return bool(self.rows[-1]["left_contact"] and self.rows[-1]["right_contact"])

    def _distance(self, target: FloatArray) -> float:
        return float(np.linalg.norm(target - self.observation["robot0_eef_pos"]))

    def _rotation_error(self) -> float:
        current = self.observation["robot0_eef_quat_site"]
        return float(np.linalg.norm(_rotation_vector(self.grasp_quat, current)))

    def _gripper_width(self) -> float:
        left, right = self.observation["robot0_gripper_qpos"]
        return float(left - right)


class _ContactReader:
    """Classifies the simulator's current contacts by what the robot touches."""

    def __init__(self, env: LiftEnv) -> None:
        model = env.model
        self.env = env
        self.left, self.right = ({model.geom(name).id for name in names} for names in _FINGER_GEOMS)
        robot_root = model.body("robot0_base").rootid[0]
        self.robot = set(
            np.flatnonzero(model.body_rootid[model.geom_bodyid] == robot_root).tolist()
        )

    def read(self, fingers_may_touch: bool) -> tuple[bool, bool, bool]:
        """Left finger on cube, right finger on cube, and whether the robot collides."""
        data, cube = self.env.data, self.env.cube_geom_id
        left = right = collision = False
        for first, second in data.contact.geom[: data.ncon].tolist():
            if (first in self.robot) == (second in self.robot):
                continue
            geom, other = (first, second) if first in self.robot else (second, first)
            if other != cube:
                collision = True
            elif geom in self.left:
                left = True
            elif geom in self.right:
                right = True
            else:
                collision = True
        if (left or right) and not fingers_may_touch:
            collision = True
        return left, right, collision


def _closing_yaw(observation: Observation, yaw_offset: float) -> tuple[float, float]:
    """The turn from the reset pose, and the world yaw of the closing axis after it.

    The closing axis is the grip site's x axis. The cube looks the same after every quarter turn,
    so the turn is the smallest that lines the axis up with a cube face.
    """
    reset_yaw = _yaw_of_x_axis(observation["robot0_eef_quat_site"])
    wanted = _yaw_of_x_axis(observation["cube_quat"]) + yaw_offset
    turn = math.remainder(wanted - reset_yaw, math.pi / 2)
    return turn, reset_yaw + turn


def _yaw_of_x_axis(quat: FloatArray) -> float:
    x, y, z, w = quat
    return math.atan2(2 * (x * y + z * w), 1 - 2 * (y * y + z * z))


def _turn_about_z(quat: FloatArray, angle: float) -> FloatArray:
    turned = np.empty(4)
    turn = np.array([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])
    mujoco.mju_mulQuat(turned, turn, np.roll(quat, 1))
    return np.roll(turned, -1)


def _rotation_vector(target: FloatArray, current: FloatArray) -> FloatArray:
    """World-frame rotation vector that turns `current` into `target`, by the shorter way."""
    inverse, difference, vector = np.empty(4), np.empty(4), np.empty(3)
    mujoco.mju_negQuat(inverse, np.roll(current, 1))
    mujoco.mju_mulQuat(difference, np.roll(target, 1), inverse)
    mujoco.mju_quat2Vel(vector, difference, 1.0)
    return vector
