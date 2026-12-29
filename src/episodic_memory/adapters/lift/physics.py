"""Hidden cube physics: apply a regime, reset an attempt, and verify the result."""

import math
from dataclasses import dataclass
from typing import Final

import mujoco
import numpy as np
from numpy.typing import ArrayLike

from episodic_memory.adapters.lift.env import CubePose, HiddenCube, LiftEnv, Observation, cube_qpos

CUBE_PRIORITY: Final = 1  # every other geom is 0
MATTE_SLIDING_FRICTION: Final = 1.0

# Compiled torsional and rolling friction of the cube. No regime changes them.
_CUBE_TORSIONAL_FRICTION: Final = 0.005
_CUBE_ROLLING_FRICTION: Final = 0.0001
_TOLERANCE: Final = 1e-9


@dataclass(frozen=True, slots=True)
class PhysicsRegime:
    """Absolute cube mass and sliding friction. Hidden from the agent."""

    mass_kg: float
    sliding_friction: float

    def __post_init__(self) -> None:
        for name, value in (
            ("mass_kg", self.mass_kg),
            ("sliding_friction", self.sliding_friction),
        ):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and positive, got {value}")


class PhysicsMismatchError(RuntimeError):
    """The simulator does not hold the state that a reset should have produced."""

    def __init__(self, field: str, expected: object, actual: object) -> None:
        super().__init__(f"{field}: expected {expected}, got {actual}")


def matte_regime(cube: HiddenCube) -> PhysicsRegime:
    """The compiled cube mass with the default sliding friction."""
    return PhysicsRegime(cube.default_mass_kg, MATTE_SLIDING_FRICTION)


def apply_regime(env: LiftEnv, regime: PhysicsRegime) -> None:
    """Write the regime to the cube and update the model constants that depend on mass."""
    model, cube = env.model, env.hidden_cube
    scale = regime.mass_kg / cube.default_mass_kg
    model.body_mass[env.cube_body_id] = regime.mass_kg
    model.body_inertia[env.cube_body_id] = np.array(cube.default_inertia) * scale
    model.geom_friction[env.cube_geom_id, 0] = regime.sliding_friction
    # With equal priorities MuJoCo takes the larger friction, so the pads would hide the cube's.
    model.geom_priority[env.cube_geom_id] = CUBE_PRIORITY
    # mj_setConst overwrites the data it is given, so the live state stays out of it.
    mujoco.mj_setConst(model, mujoco.MjData(model))


def verify_reset(env: LiftEnv, regime: PhysicsRegime, pose: CubePose) -> None:
    """Check the model and state against what `reset_attempt` should have produced.

    Raises:
        PhysicsMismatchError: names the first field that differs by more than 1e-9.
    """
    model, data, cube = env.model, env.data, env.hidden_cube
    body, geom = env.cube_body_id, env.cube_geom_id

    _check("cube mass", regime.mass_kg, model.body_mass[body])
    _check("cube subtree mass", regime.mass_kg, model.body_subtreemass[body])
    inertia = np.array(cube.default_inertia) * (regime.mass_kg / cube.default_mass_kg)
    _check("cube inertia", inertia, model.body_inertia[body])
    friction = [regime.sliding_friction, _CUBE_TORSIONAL_FRICTION, _CUBE_ROLLING_FRICTION]
    _check("cube friction", friction, model.geom_friction[geom])
    _check("cube priority", CUBE_PRIORITY, model.geom_priority[geom])
    highest_other = int(np.delete(model.geom_priority, geom).max())
    if highest_other >= CUBE_PRIORITY:
        raise PhysicsMismatchError(
            "highest priority of other geoms", f"below {CUBE_PRIORITY}", highest_other
        )
    _check("cube size", cube.half_size_m, model.geom_size[geom])

    joint = model.joint("cube_joint0")
    qpos, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
    expected_qpos = cube_qpos(env, pose)
    _check("cube position", expected_qpos[:3], data.qpos[qpos : qpos + 3])
    _check("cube quaternion", expected_qpos[3:], data.qpos[qpos + 3 : qpos + 7])
    _check("cube velocity", np.zeros(6), data.qvel[dof : dof + 6])

    gripper = env.raw.robots[0].gripper["right"]
    fingers = [model.joint(name) for name in gripper.joints]
    _check("gripper position", gripper.init_qpos, data.qpos[[int(j.qposadr[0]) for j in fingers]])
    _check("finger velocity", np.zeros(2), data.qvel[[int(j.dofadr[0]) for j in fingers]])
    _check("gripper action", np.zeros(gripper.dof), gripper.current_action)


def reset_attempt(env: LiftEnv, regime: PhysicsRegime, pose: CubePose) -> Observation:
    """Start an attempt from a clean state. The only production reset path.

    Raises:
        ValueError: if the pose is not on the table.
        PhysicsMismatchError: if the reset left anything other than the requested state.
    """
    env.reset()
    apply_regime(env, regime)
    env.set_cube_pose(pose)
    verify_reset(env, regime, pose)
    return env.observe()


def _check(field: str, expected: ArrayLike, actual: ArrayLike) -> None:
    want, got = np.asarray(expected, dtype=np.float64), np.asarray(actual, dtype=np.float64)
    # NaN fails the comparison and so counts as a mismatch.
    if want.shape != got.shape or not np.all(np.abs(got - want) <= _TOLERANCE):
        raise PhysicsMismatchError(field, want, got)
