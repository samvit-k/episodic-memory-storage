"""Checklist 2.3: regime application and reset.

Expected values come from the unpublished M2 specification. Measured values go to
artifacts/m2/regime_reset.json, including those of a failing check.
"""

import hashlib
import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
from numpy.typing import NDArray

from episodic_memory.adapters.lift import env as env_module
from episodic_memory.adapters.lift import physics as physics_module
from episodic_memory.adapters.lift.env import CubePose, LiftEnv, make_lift_env
from episodic_memory.adapters.lift.physics import (
    CUBE_PRIORITY,
    MATTE_SLIDING_FRICTION,
    PhysicsMismatchError,
    PhysicsRegime,
    apply_regime,
    matte_regime,
    reset_attempt,
    verify_reset,
)

M2_TEST_SEED = 0
M2_TEST_GLOSSY = PhysicsRegime(mass_kg=0.9, sliding_friction=0.30)
CENTRE = CubePose(0.0, 0.0, 0.0)
ARTIFACT = Path(__file__).resolve().parents[2] / "artifacts" / "m2" / "regime_reset.json"

REQUIRED_CHANGES = {
    "body_mass",
    "body_inertia",
    "body_subtreemass",
    "body_invweight0",
    "dof_invweight0",
    "dof_M0",
    "geom_friction",
    "geom_priority",
}
# Not in the specification's list. mj_setConst, which it requires, derives both from the centre of
# mass at qpos0. MuJoCo reads them only for centre-of-mass tracking cameras and lights, and the
# test below asserts that this model has none.
TRACKING_ONLY_CHANGES = {"cam_poscom0", "light_poscom0"}
# robosuite recolours sites on reset.
IGNORED = {"site_rgba"}
# MuJoCo compiles NaN normals for degenerate polygons of some visual meshes. NaN equals NaN here
# and in no other field.
NAN_FIELDS = {"mesh_polynormal"}
DATA_FIELDS = ("qpos", "qvel", "ctrl", "qacc", "qacc_warmstart", "xpos")

Array = NDArray[Any]
Snapshot = dict[str, Array]


def regime_of(env: LiftEnv, name: str) -> PhysicsRegime:
    return matte_regime(env.hidden_cube) if name == "matte" else M2_TEST_GLOSSY


def gripper(env: LiftEnv) -> Any:
    return env.raw.robots[0].gripper["right"]


def cube_adr(env: LiftEnv) -> tuple[int, int]:
    joint = env.model.joint("cube_joint0")
    return int(joint.qposadr[0]), int(joint.dofadr[0])


def finger_joint(env: LiftEnv) -> Any:
    return env.model.joint("gripper0_right_finger_joint1")


def model_arrays(env: LiftEnv) -> Snapshot:
    """Copies of every numeric model array, plus the statistics the solver scales by."""
    model = env.model
    arrays = {}
    for name in dir(model):
        value = None if name.startswith("_") else getattr(model, name)
        if isinstance(value, np.ndarray) and value.dtype.kind in "biuf" and name not in IGNORED:
            arrays[name] = value.copy()
    for name in ("meaninertia", "meanmass", "meansize", "extent"):
        arrays[f"stat.{name}"] = np.array(getattr(model.stat, name))
    return arrays


def snapshot(env: LiftEnv) -> Snapshot:
    snap = {f"model.{name}": value for name, value in model_arrays(env).items()}
    snap |= {f"data.{name}": getattr(env.data, name).copy() for name in DATA_FIELDS}
    snap["data.time"] = np.array(env.data.time)
    snap["gripper.current_action"] = np.array(gripper(env).current_action, dtype=np.float64)
    return snap


def differences(left: Snapshot, right: Snapshot) -> dict[str, float | str]:
    """Fields that are not exactly equal, with the size of the largest difference."""
    assert left.keys() == right.keys()
    found: dict[str, float | str] = {}
    for name, a in left.items():
        b = right[name]
        equal_nan = name.removeprefix("model.") in NAN_FIELDS
        if np.array_equal(a, b, equal_nan=equal_nan):
            continue
        same_shape = a.shape == b.shape
        found[name] = (
            float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            if same_shape
            else f"shape {a.shape} != {b.shape}"
        )
    return found


def sha256(path: str | None) -> str:
    assert path is not None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def shared_env() -> Iterator[LiftEnv]:
    env = make_lift_env(M2_TEST_SEED)
    yield env
    env.close()


@pytest.fixture
def env(shared_env: LiftEnv) -> LiftEnv:
    """The shared environment after a matte reset. test_no_residue proves that this is clean."""
    reset_attempt(shared_env, matte_regime(shared_env.hidden_cube), CENTRE)
    return shared_env


@pytest.fixture
def fresh_env() -> Iterator[LiftEnv]:
    env = make_lift_env(M2_TEST_SEED)
    yield env
    env.close()


@pytest.fixture(scope="module")
def evidence() -> Iterator[dict[str, Any]]:
    """Collects measurements and writes them once every section has been measured."""
    measured: dict[str, Any] = {}
    yield measured
    sections = {"inertia", "table_force_matte", "table_force_glossy", "residue"}
    if sections <= measured.keys():
        report = {
            "schema_version": 1,
            "command": "uv run pytest tests/gates/test_regime_reset.py -v",
            "seed": M2_TEST_SEED,
            "source_sha256": {
                "env.py": sha256(env_module.__file__),
                "physics.py": sha256(physics_module.__file__),
            },
            **measured,
        }
        ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
        ARTIFACT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


@pytest.mark.parametrize("bad", [0.0, -0.1, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", ["mass_kg", "sliding_friction"])
def test_regime_rejects_invalid_values(field: str, bad: float) -> None:
    values = {"mass_kg": 0.5, "sliding_friction": 0.5, field: bad}
    with pytest.raises(ValueError):
        PhysicsRegime(**values)


def test_matte_regime_is_the_default_cube(env: LiftEnv) -> None:
    assert (CUBE_PRIORITY, MATTE_SLIDING_FRICTION) == (1, 1.0)
    assert matte_regime(env.hidden_cube) == PhysicsRegime(env.hidden_cube.default_mass_kg, 1.0)


@pytest.mark.parametrize("name", ["matte", "glossy"])
def test_regime_reaches_the_model(env: LiftEnv, name: str) -> None:
    regime = regime_of(env, name)
    apply_regime(env, regime)
    geom, body = env.cube_geom_id, env.cube_body_id
    # Only the sliding component changes; torsional and rolling stay at 0.005 and 0.0001.
    np.testing.assert_allclose(
        env.model.geom_friction[geom], [regime.sliding_friction, 0.005, 0.0001], rtol=0, atol=1e-12
    )
    assert env.model.body_mass[body] == pytest.approx(regime.mass_kg, abs=1e-12)
    assert env.model.geom_priority[geom] == 1
    assert np.delete(env.model.geom_priority, geom).max() == 0


def test_inertia_scales_with_mass(env: LiftEnv, evidence: dict[str, Any]) -> None:
    cube, body = env.hidden_cube, env.cube_body_id
    matte = env.model.body_inertia[body].copy()
    apply_regime(env, M2_TEST_GLOSSY)
    glossy = env.model.body_inertia[body].copy()
    # Same shape at uniform density: I_glossy = I_default * 0.9 / m_default
    expected = np.array(cube.default_inertia) * 0.9 / cube.default_mass_kg
    evidence["inertia"] = {
        "default_mass_kg": cube.default_mass_kg,
        "glossy_mass_kg": float(env.model.body_mass[body]),
        "matte": matte.tolist(),
        "glossy": glossy.tolist(),
        "glossy_expected": expected.tolist(),
    }
    np.testing.assert_allclose(matte, cube.default_inertia, rtol=1e-12)
    np.testing.assert_allclose(glossy, expected, rtol=1e-12)


def test_applying_twice_does_not_compound(env: LiftEnv) -> None:
    matte = model_arrays(env)
    apply_regime(env, M2_TEST_GLOSSY)
    once = model_arrays(env)
    apply_regime(env, M2_TEST_GLOSSY)
    assert differences(model_arrays(env), once) == {}
    apply_regime(env, matte_regime(env.hidden_cube))
    assert differences(model_arrays(env), matte) == {}


@pytest.mark.parametrize("name", ["matte", "glossy"])
def test_derived_mass_constants_follow_mass(env: LiftEnv, name: str) -> None:
    regime = regime_of(env, name)
    apply_regime(env, regime)
    body, (_, dof) = env.cube_body_id, cube_adr(env)
    # A free body has no children, so its subtree is itself, and its translational inverse
    # weight at qpos0 is 1/m: 1/0.9 = 1.111 for glossy.
    assert env.model.body_subtreemass[body] == pytest.approx(regime.mass_kg, rel=1e-9)
    assert env.model.body_invweight0[body, 0] == pytest.approx(1 / regime.mass_kg, rel=1e-6)
    np.testing.assert_allclose(
        env.model.dof_invweight0[dof : dof + 3], np.full(3, 1 / regime.mass_kg), rtol=1e-6
    )


def test_apply_regime_leaves_live_state_alone(env: LiftEnv) -> None:
    for _ in range(3):
        env.step(np.array([1.0, 0.5, -1.0, 0.0, 0.0, 0.2, 1.0]))
    qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
    assert np.abs(qvel).max() > 1e-3
    apply_regime(env, M2_TEST_GLOSSY)
    np.testing.assert_array_equal(env.data.qpos, qpos)
    np.testing.assert_array_equal(env.data.qvel, qvel)


def test_only_the_listed_model_arrays_change(env: LiftEnv, fresh_env: LiftEnv) -> None:
    default = model_arrays(fresh_env)
    # Matte writes the default values, so only the priority differs from a fresh model.
    assert set(differences(model_arrays(env), default)) == {"geom_priority"}

    reset_attempt(env, M2_TEST_GLOSSY, CENTRE)
    glossy = model_arrays(env)
    changed = {name for name in differences(glossy, default) if not name.startswith("stat.")}
    assert REQUIRED_CHANGES <= changed
    assert changed - REQUIRED_CHANGES <= TRACKING_ONLY_CHANGES
    fixed = int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED)
    assert set(env.model.cam_mode) == {fixed} and set(env.model.light_mode) == {fixed}

    def where(name: str) -> list[list[int]]:
        return np.argwhere(glossy[name] != default[name]).tolist()

    assert where("geom_friction") == [[env.cube_geom_id, 0]]
    assert where("geom_priority") == [[env.cube_geom_id]]
    # Mass and inertia of no other body; the world's subtree also holds the cube.
    assert where("body_mass") == [[env.cube_body_id]]
    assert {row for row, _ in where("body_inertia")} == {env.cube_body_id}
    assert where("body_subtreemass") == [[0], [env.cube_body_id]]


# Each entry changes one thing, by far more than 1e-9 and far less than a regime change.
def _add(array: Array, index: Any, amount: float) -> None:
    array[index] += amount


TAMPERINGS: dict[str, tuple[str, Callable[[LiftEnv], None]]] = {
    "mass": ("mass", lambda e: _add(e.model.body_mass, e.cube_body_id, 1e-6)),
    "subtree-mass": ("mass", lambda e: _add(e.model.body_subtreemass, e.cube_body_id, 1e-6)),
    "inertia": ("inertia", lambda e: _add(e.model.body_inertia, (e.cube_body_id, 1), 1e-7)),
    "sliding-friction": (
        "friction",
        lambda e: _add(e.model.geom_friction, (e.cube_geom_id, 0), 1e-6),
    ),
    "torsional-friction": (
        "friction",
        lambda e: _add(e.model.geom_friction, (e.cube_geom_id, 1), 1e-6),
    ),
    "rolling-friction": (
        "friction",
        lambda e: _add(e.model.geom_friction, (e.cube_geom_id, 2), 1e-6),
    ),
    "priority-lost": ("priority", lambda e: _add(e.model.geom_priority, e.cube_geom_id, -1)),
    "priority-too-high": ("priority", lambda e: _add(e.model.geom_priority, e.cube_geom_id, 1)),
    "pad-priority-tied": ("priority", lambda e: _add(e.model.geom_priority, e.pad_geom_ids[1], 1)),
    "cube-size": ("size", lambda e: _add(e.model.geom_size, (e.cube_geom_id, 2), 1e-6)),
    "cube-x": ("pos|cube", lambda e: _add(e.data.qpos, cube_adr(e)[0], 1e-6)),
    "cube-z": ("pos|cube", lambda e: _add(e.data.qpos, cube_adr(e)[0] + 2, 1e-6)),
    "cube-yaw": ("quat|yaw|pos|cube", lambda e: _add(e.data.qpos, cube_adr(e)[0] + 6, 1e-6)),
    "cube-velocity": ("vel|cube", lambda e: _add(e.data.qvel, cube_adr(e)[1], 1e-6)),
    "gripper-qpos": ("gripper", lambda e: _add(e.data.qpos, finger_joint(e).qposadr[0], 1e-6)),
    "finger-velocity": (
        "gripper|finger",
        lambda e: _add(e.data.qvel, finger_joint(e).dofadr[0], 1e-6),
    ),
    "gripper-current-action": (
        "gripper|action",
        lambda e: setattr(gripper(e), "current_action", np.array([0.2, -0.2])),
    ),
}


@contextmanager
def restored(env: LiftEnv) -> Iterator[None]:
    """Undo a tampering; a reset would not, because cube size is never rewritten."""
    owners = [
        *((env.model, f) for f in ("body_mass", "body_subtreemass", "body_inertia")),
        *((env.model, f) for f in ("geom_friction", "geom_priority", "geom_size")),
        *((env.data, f) for f in ("qpos", "qvel")),
    ]
    saved = [getattr(owner, field).copy() for owner, field in owners]
    current_action = np.array(gripper(env).current_action)
    try:
        yield
    finally:
        for (owner, field), value in zip(owners, saved, strict=True):
            getattr(owner, field)[:] = value
        gripper(env).current_action = current_action


@pytest.mark.parametrize("name", TAMPERINGS)
def test_verify_reset_catches_each_tampering(env: LiftEnv, name: str) -> None:
    field, tamper = TAMPERINGS[name]
    reset_attempt(env, M2_TEST_GLOSSY, CENTRE)
    with restored(env):
        tamper(env)
        with pytest.raises(PhysicsMismatchError, match=f"(?i){field}"):
            verify_reset(env, M2_TEST_GLOSSY, CENTRE)
    # Control: without the tampering the same call passes, so nothing else raised.
    verify_reset(env, M2_TEST_GLOSSY, CENTRE)


def test_verify_reset_catches_a_plain_reset(env: LiftEnv) -> None:
    """robosuite's own reset keeps the glossy cube, which is the bug seen in the smoke test."""
    reset_attempt(env, M2_TEST_GLOSSY, CENTRE)
    env.reset()
    env.set_cube_pose(CENTRE)
    verify_reset(env, M2_TEST_GLOSSY, CENTRE)
    with pytest.raises(PhysicsMismatchError):
        verify_reset(env, matte_regime(env.hidden_cube), CENTRE)


def test_verify_reset_catches_wrong_expected_pose(env: LiftEnv) -> None:
    with pytest.raises(PhysicsMismatchError):
        verify_reset(env, matte_regime(env.hidden_cube), CubePose(0.0, 0.0, 0.01))


def test_reset_attempt_applies_the_pose_and_returns_it(env: LiftEnv) -> None:
    obs = reset_attempt(env, M2_TEST_GLOSSY, CubePose(0.03, -0.02, 0.4))
    z = 0.8 + env.hidden_cube.half_size_m[2]
    np.testing.assert_allclose(obs["cube_pos"], [0.03, -0.02, z], rtol=0, atol=1e-9)
    # xyzw: sin(0.2) = 0.198669, cos(0.2) = 0.980067
    np.testing.assert_allclose(obs["cube_quat"], [0.0, 0.0, 0.198669, 0.980067], rtol=0, atol=1e-6)


def cube_contacts(env: LiftEnv) -> tuple[float, set[int]]:
    """Upward force of the table on the cube in newtons, and the geoms touching the cube."""
    force, touching = 0.0, set()
    for index in range(env.data.ncon):
        contact = env.data.contact[index]
        geom1, geom2 = int(contact.geom[0]), int(contact.geom[1])
        if env.cube_geom_id not in (geom1, geom2):
            continue
        other = geom1 if geom2 == env.cube_geom_id else geom2
        touching.add(other)
        if other != env.table_geom_id:
            continue
        wrench = np.zeros(6)
        mujoco.mj_contactForce(env.model, env.data, index, wrench)
        # Rows of frame are the contact axes, normal first, so the transpose maps to world. The
        # normal points from geom[0] to geom[1], so the force acts on geom[1].
        world = contact.frame.reshape(3, 3).T @ wrench[:3]
        force += float(world[2]) * (1.0 if geom2 == env.cube_geom_id else -1.0)
    return force, touching


@pytest.mark.parametrize("name", ["matte", "glossy"])
def test_resting_table_force_equals_weight(
    env: LiftEnv, evidence: dict[str, Any], name: str
) -> None:
    regime = regime_of(env, name)
    reset_attempt(env, regime, CENTRE)
    samples, touching = [], set()
    for step in range(40):
        env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
        force, geoms = cube_contacts(env)
        touching |= geoms
        if step >= 30:
            samples.append(force)
    # Glossy: 0.9 kg * 9.81 m/s^2 = 8.829 N. Matte for seed 0: about 0.0702 * 9.81 = 0.689 N.
    assert env.model.opt.gravity[2] == pytest.approx(-9.81)
    weight = regime.mass_kg * 9.81
    evidence[f"table_force_{name}"] = {
        "mass_kg": regime.mass_kg,
        "weight_n": weight,
        "samples_n": samples,
        "max_relative_error": max(abs(s - weight) / weight for s in samples),
        "tolerance": 0.02,
    }
    assert touching == {env.table_geom_id}
    assert len(samples) == 10
    assert all(abs(s - weight) <= 0.02 * weight for s in samples), samples


def sliding_rollout(env: LiftEnv, steps: int) -> Array:
    """Slide the cube while the arm and gripper move. Returns the cube qpos after each step."""
    qpos, dof = cube_adr(env)
    env.data.qvel[dof] = 0.5
    path = []
    for step in range(steps):
        env.step(np.array([0.5, -0.5, 0.2, 0.1, 0.0, 0.3, 1.0 if step % 4 else -1.0]))
        path.append(env.data.qpos[qpos : qpos + 7].copy())
    return np.array(path)


def test_no_residue_over_twenty_alternating_resets(
    env: LiftEnv, fresh_env: LiftEnv, evidence: dict[str, Any]
) -> None:
    first: dict[str, Snapshot] = {}
    residue: dict[str, dict[str, float | str]] = {}
    paths: dict[int, Array] = {}
    names = ["matte", "glossy"] * 10
    last_matte = 18
    for index, name in enumerate(names):
        reset_attempt(env, regime_of(env, name), CENTRE)
        current = snapshot(env)
        found = differences(current, first.setdefault(name, current))
        if index == last_matte:
            reset_attempt(fresh_env, regime_of(fresh_env, "matte"), CENTRE)
            against_fresh = differences(current, snapshot(fresh_env))
            if against_fresh:
                residue["last matte against fresh environment"] = against_fresh
        if found:
            residue[f"reset {index} {name}"] = found
        paths[index] = sliding_rollout(env, 20 if index in (0, last_matte) else 5)
        # The steps must really disturb what the next reset has to clean.
        disturbed = differences(snapshot(env), current)
        assert {"data.qpos", "data.qvel", "data.ctrl", "gripper.current_action"} <= set(disturbed)

    rollout_error = float(np.max(np.abs(paths[last_matte] - paths[0])))
    evidence["residue"] = {
        "resets": len(names),
        "fields_compared": len(first["matte"]),
        "differences": residue,
        "rollout_steps": 20,
        "rollout_max_abs_cube_qpos_difference": rollout_error,
    }
    assert len(names) == 20
    assert residue == {}
    # The cube slid, so the rollout depends on friction, and the two regimes are distinct.
    assert abs(paths[0][-1, 0]) > 0.005
    assert not np.array_equal(paths[1], paths[0][:5])
    np.testing.assert_array_equal(paths[last_matte], paths[0])
