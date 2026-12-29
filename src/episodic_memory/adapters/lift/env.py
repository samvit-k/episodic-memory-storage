"""The robosuite Lift task with a Panda arm, headless and with a placeable cube."""

import math
from dataclasses import dataclass
from typing import Any, Final

import mujoco
import numpy as np
import robosuite
from numpy.typing import NDArray
from robosuite.controllers import load_composite_controller_config

FloatArray = NDArray[np.float64]
Observation = dict[str, FloatArray]

ACTION_DIM: Final = 7
CONTROL_FREQ_HZ: Final = 20
GRIPPER_OPEN: Final = -1.0
GRIPPER_CLOSE: Final = 1.0

_TABLE_HALF_WIDTH_M: Final = 0.4
_CONTROLLER_TYPES: Final = {"right": "OSC_POSE", "right_gripper": "GRIP"}


@dataclass(frozen=True, slots=True)
class CubePose:
    """Cube placement in the world frame. The cube always rests on the table top."""

    x: float
    y: float
    yaw: float  # radians


@dataclass(frozen=True, slots=True)
class HiddenCube:
    """Compiled cube properties. Evaluation metadata; never goes to the agent."""

    half_size_m: tuple[float, float, float]
    default_mass_kg: float
    default_inertia: tuple[float, float, float]


class LiftEnv:
    """Typed boundary around a robosuite Lift environment. Build it with `make_lift_env`."""

    def __init__(self, raw: Any) -> None:
        """Wrap a Lift environment whose model still holds its compiled values."""
        self.raw: Any = raw
        _check_controller(raw)

        model = self.model
        self.cube_body_id: int = model.body("cube_main").id
        self.cube_geom_id: int = model.geom("cube_g0").id
        self.table_geom_id: int = model.geom("table_collision").id
        self.pad_geom_ids: tuple[int, int] = (
            model.geom("gripper0_right_finger1_pad_collision").id,
            model.geom("gripper0_right_finger2_pad_collision").id,
        )
        self.table_height_m: float = float(raw.table_offset[2])

        collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        cube_geoms = np.flatnonzero((model.geom_bodyid == self.cube_body_id) & collides).tolist()
        if cube_geoms != [self.cube_geom_id]:
            names = [model.geom(geom).name for geom in cube_geoms]
            raise RuntimeError(f"expected cube_g0 as the only cube contact geom, got {names}")

        self.hidden_cube: HiddenCube = HiddenCube(
            half_size_m=_triple(model.geom_size[self.cube_geom_id]),
            default_mass_kg=float(model.body_mass[self.cube_body_id]),
            default_inertia=_triple(model.body_inertia[self.cube_body_id]),
        )

    @property
    def model(self) -> Any:
        """The raw `mujoco.MjModel`."""
        return self.raw.sim.model._model

    @property
    def data(self) -> Any:
        """The raw `mujoco.MjData`."""
        return self.raw.sim.data._data

    @property
    def action_dim(self) -> int:
        return int(self.raw.action_dim)

    def reset(self) -> None:
        """Run robosuite's reset. It keeps modified physics; use `reset_attempt` for attempts."""
        self.raw.reset()

    def set_cube_pose(self, pose: CubePose) -> None:
        """Place the cube at rest on the table and recompute the derived state.

        Raises:
            ValueError: if the pose is not finite or its centre is not over the table.
        """
        if not all(math.isfinite(value) for value in (pose.x, pose.y, pose.yaw)):
            raise ValueError(f"cube pose must be finite, got {pose}")
        if abs(pose.x) >= _TABLE_HALF_WIDTH_M or abs(pose.y) >= _TABLE_HALF_WIDTH_M:
            raise ValueError(f"cube pose must be on the table (|x|, |y| < 0.4 m), got {pose}")

        joint = self.model.joint("cube_joint0")
        qpos, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.data.qpos[qpos : qpos + 7] = cube_qpos(self, pose)
        self.data.qvel[dof : dof + 6] = 0.0
        # Earlier forward passes used other physics, so their solution must not seed the solver.
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def observe(self) -> Observation:
        """Current observation, recomputed from the simulator state."""
        observations = self.raw._get_observations(force_update=True)
        return {key: np.array(value, dtype=np.float64) for key, value in observations.items()}

    def step(self, action: FloatArray) -> Observation:
        """Apply one control step and return the observation after it.

        Raises:
            ValueError: if the action is not seven finite values in [-1, 1], or its gripper
                value is not exactly `GRIPPER_OPEN` or `GRIPPER_CLOSE`.
        """
        if np.shape(action) != (ACTION_DIM,):
            raise ValueError(f"action must have shape ({ACTION_DIM},), got {np.shape(action)}")
        # NaN fails the comparison, so this also rejects non-finite values.
        if not np.all(np.abs(action) <= 1.0):
            raise ValueError(f"action must be finite and within [-1, 1], got {action}")
        if action[6] not in (GRIPPER_OPEN, GRIPPER_CLOSE):
            raise ValueError(f"gripper action must be -1.0 or 1.0, got {action[6]}")
        self.raw.step(action)
        return self.observe()

    def close(self) -> None:
        self.raw.close()


def make_lift_env(seed: int) -> LiftEnv:
    """Create a headless Lift environment. The seed fixes the cube size.

    Raises:
        RuntimeError: if robosuite builds a different controller, action space or cube.
    """
    raw = robosuite.make(
        "Lift",
        robots="Panda",
        seed=seed,
        hard_reset=False,
        initialization_noise=None,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=True,
        control_freq=CONTROL_FREQ_HZ,
        ignore_done=True,
        renderer="mujoco",
        controller_configs=load_composite_controller_config(robot="Panda"),
    )
    return LiftEnv(raw)


def cube_qpos(env: LiftEnv, pose: CubePose) -> FloatArray:
    """Free joint position of the resting cube: x, y, z, then the wxyz quaternion."""
    z = env.table_height_m + env.hidden_cube.half_size_m[2]
    half_yaw = pose.yaw / 2
    return np.array([pose.x, pose.y, z, math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)])


def _check_controller(raw: Any) -> None:
    controller = raw.robots[0].composite_controller
    types = {part: config["type"] for part, config in controller.part_controller_config.items()}
    if controller.name != "BASIC" or types != _CONTROLLER_TYPES:
        raise RuntimeError(
            f"expected a BASIC controller with {_CONTROLLER_TYPES}, got {controller.name} {types}"
        )
    if raw.action_dim != ACTION_DIM:
        raise RuntimeError(f"expected action dimension {ACTION_DIM}, got {raw.action_dim}")


def _triple(values: FloatArray) -> tuple[float, float, float]:
    first, second, third = values.tolist()
    return first, second, third
