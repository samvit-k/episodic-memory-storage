"""Checklist 2.2: Lift environment smoke test.

Expected values come from the unpublished M2 specification.
"""

import math
import subprocess
import sys
from collections.abc import Iterator

import numpy as np
import pytest
from numpy.typing import NDArray

from episodic_memory.adapters.lift.env import (
    ACTION_DIM,
    CONTROL_FREQ_HZ,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    CubePose,
    LiftEnv,
    make_lift_env,
)

M2_TEST_SEED = 0
OTHER_SEED = 1

EXPECTED_SHAPES = {
    "robot0_joint_pos": (7,),
    "robot0_eef_pos": (3,),
    "robot0_eef_quat": (4,),
    "robot0_eef_quat_site": (4,),
    "robot0_gripper_qpos": (2,),
    "robot0_gripper_qvel": (2,),
    "cube_pos": (3,),
    "cube_quat": (4,),
    "gripper_to_cube_pos": (3,),
}
EXPECTED_STATE_KEYS = {"robot0_proprio-state", "object-state"}


def action(gripper: float, first: float = 0.0) -> NDArray[np.float64]:
    return np.array([first, 0.0, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float64)


@pytest.fixture(scope="module")
def shared_env() -> Iterator[LiftEnv]:
    env = make_lift_env(M2_TEST_SEED)
    yield env
    env.close()


@pytest.fixture
def env(shared_env: LiftEnv) -> LiftEnv:
    """The shared environment, reset so that no test depends on the one before it."""
    shared_env.reset()
    return shared_env


def test_core_package_does_not_import_simulator() -> None:
    code = (
        "import sys, episodic_memory; "
        "bad = [m for m in sys.modules if m.split('.')[0] in ('robosuite', 'mujoco') "
        "or m.startswith('episodic_memory.adapters')]; "
        "assert not bad, bad"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_constants() -> None:
    assert (ACTION_DIM, CONTROL_FREQ_HZ, GRIPPER_OPEN, GRIPPER_CLOSE) == (7, 20, -1.0, 1.0)


def test_action_dimension_is_seven(env: LiftEnv) -> None:
    low, high = env.raw.action_spec
    assert env.action_dim == 7
    assert env.raw.action_dim == 7
    np.testing.assert_array_equal(low, -np.ones(7))
    np.testing.assert_array_equal(high, np.ones(7))
    assert env.raw.control_freq == 20


def test_controller_is_basic_osc_pose_grip(env: LiftEnv) -> None:
    controller = env.raw.robots[0].composite_controller
    assert controller.name == "BASIC"
    # The gripper controller object calls itself JOINT_VELOCITY; its configured type is GRIP.
    types = {part: cfg["type"] for part, cfg in controller.part_controller_config.items()}
    assert types == {"right": "OSC_POSE", "right_gripper": "GRIP"}


def test_headless(env: LiftEnv) -> None:
    env.step(action(GRIPPER_OPEN))
    assert env.raw.has_renderer is False
    assert env.raw.has_offscreen_renderer is False
    assert env.raw.viewer is None
    assert env.raw.sim._render_context_offscreen is None


def test_observation_keys_shapes_and_no_images(env: LiftEnv) -> None:
    for obs in (env.observe(), env.step(action(GRIPPER_OPEN))):
        assert isinstance(obs, dict)
        assert set(EXPECTED_SHAPES) | EXPECTED_STATE_KEYS <= set(obs)
        for key, shape in EXPECTED_SHAPES.items():
            assert obs[key].shape == shape, key
        for key, value in obs.items():
            assert "image" not in key and "depth" not in key
            assert value.dtype == np.float64, key
            assert np.isfinite(value).all(), key


def test_step_returns_the_state_after_the_step(env: LiftEnv) -> None:
    """An observation cached before the last physics substep would differ from a forced one."""
    for _ in range(3):
        stepped = env.step(action(GRIPPER_OPEN, first=1.0))
    fresh = env.observe()
    for key in EXPECTED_SHAPES:
        np.testing.assert_array_equal(stepped[key], fresh[key], err_msg=key)


def test_control_step_is_fifty_milliseconds(env: LiftEnv) -> None:
    before = env.data.time
    env.step(action(GRIPPER_OPEN))
    # 1 / 20 Hz = 0.05 s
    assert env.data.time - before == pytest.approx(0.05, abs=1e-9)


def test_gripper_opens_then_closes(env: LiftEnv) -> None:
    env.set_cube_pose(CubePose(0.25, 0.25, 0.0))  # the gripper starts near x = -0.10, y = 0

    def width(obs: dict[str, NDArray[np.float64]]) -> float:
        return float(obs["robot0_gripper_qpos"][0] - obs["robot0_gripper_qpos"][1])

    # Starts half open: 0.020833 - (-0.020833) = 0.041666
    assert width(env.observe()) == pytest.approx(0.041666, abs=1e-6)
    for _ in range(20):
        obs = env.step(action(GRIPPER_OPEN))
    assert width(obs) > 0.07
    for _ in range(40):
        obs = env.step(action(GRIPPER_CLOSE))
    assert width(obs) < 0.01


VALID = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(np.array(VALID[:6]), id="six-elements"),
        pytest.param(np.array([0.0, *VALID]), id="eight-elements"),
        pytest.param(np.array([VALID]), id="two-dimensional"),
        pytest.param(np.array([math.nan, *VALID[1:]]), id="nan"),
        pytest.param(np.array([math.inf, *VALID[1:]]), id="inf"),
        pytest.param(np.array([*VALID[:6], math.nan]), id="nan-gripper"),
        pytest.param(np.array([1.0 + 1e-6, *VALID[1:]]), id="above-one"),
        pytest.param(np.array([*VALID[:5], -1.0 - 1e-6, -1.0]), id="below-minus-one"),
        pytest.param(np.array([*VALID[:6], 0.0]), id="gripper-zero"),
        pytest.param(np.array([*VALID[:6], 0.5]), id="gripper-half"),
        pytest.param(np.array([*VALID[:6], 0.999999]), id="gripper-almost-closed"),
    ],
)
def test_step_rejects_bad_action_without_stepping(env: LiftEnv, bad: NDArray[np.float64]) -> None:
    time, qpos = env.data.time, env.data.qpos.copy()
    with pytest.raises(ValueError):
        env.step(bad)
    assert env.data.time == time
    np.testing.assert_array_equal(env.data.qpos, qpos)


@pytest.mark.parametrize("gripper", [GRIPPER_OPEN, GRIPPER_CLOSE])
def test_step_accepts_range_boundaries(env: LiftEnv, gripper: float) -> None:
    env.step(np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, gripper]))


def test_cube_size_is_kept_over_resets(env: LiftEnv) -> None:
    captured = env.hidden_cube
    for _ in range(5):
        env.reset()
        np.testing.assert_array_equal(env.model.geom_size[env.cube_geom_id], captured.half_size_m)
    assert env.hidden_cube == captured


def test_cube_size_depends_only_on_seed(shared_env: LiftEnv) -> None:
    cubes = []
    for seed in (M2_TEST_SEED, OTHER_SEED):
        other = make_lift_env(seed)
        cubes.append(other.hidden_cube)
        other.close()
    assert cubes[0] == shared_env.hidden_cube
    assert cubes[1].half_size_m != shared_env.hidden_cube.half_size_m
    for cube in cubes:
        assert len(cube.half_size_m) == 3
        assert all(0.020 <= half <= 0.022 for half in cube.half_size_m)


def test_hidden_cube_mass_and_inertia_match_a_box(env: LiftEnv) -> None:
    cube = env.hidden_cube
    a, b, c = cube.half_size_m
    # Box of density 1000: m = 1000 * (2a)(2b)(2c) = 8000abc
    mass = 8000 * a * b * c
    assert cube.default_mass_kg == pytest.approx(mass, rel=1e-9)
    # Solid box with half-extents: I_x = m (b^2 + c^2) / 3, and so on. MuJoCo may reorder axes.
    inertia = sorted(mass * s / 3 for s in (b * b + c * c, a * a + c * c, a * a + b * b))
    assert sorted(cube.default_inertia) == pytest.approx(inertia, rel=1e-9)


def test_hidden_physics_is_not_observed(env: LiftEnv) -> None:
    words = ("mass", "friction", "inertia", "size", "regime", "finish")
    assert [key for key in env.observe() if any(word in key.lower() for word in words)] == []


def test_ids_name_the_expected_geoms(env: LiftEnv) -> None:
    assert env.model.body(env.cube_body_id).name == "cube_main"
    assert env.model.geom(env.cube_geom_id).name == "cube_g0"
    assert env.model.geom(env.table_geom_id).name == "table_collision"
    assert [env.model.geom(i).name for i in env.pad_geom_ids] == [
        "gripper0_right_finger1_pad_collision",
        "gripper0_right_finger2_pad_collision",
    ]
    # Lift puts the table top at z = 0.8 m.
    assert env.table_height_m == pytest.approx(0.8, abs=1e-12)


@pytest.mark.parametrize(
    "pose",
    [
        CubePose(math.nan, 0.0, 0.0),
        CubePose(0.0, math.inf, 0.0),
        CubePose(0.0, 0.0, math.nan),
        CubePose(0.0, 0.0, -math.inf),
        CubePose(0.4, 0.0, 0.0),
        CubePose(-0.4, 0.0, 0.0),
        CubePose(0.0, 0.4, 0.0),
        CubePose(0.0, -0.4, 0.0),
        CubePose(1.0, 0.0, 0.0),
    ],
    ids=str,
)
def test_set_cube_pose_rejects_bad_pose_without_moving(env: LiftEnv, pose: CubePose) -> None:
    qpos = env.data.qpos.copy()
    with pytest.raises(ValueError):
        env.set_cube_pose(pose)
    np.testing.assert_array_equal(env.data.qpos, qpos)


@pytest.mark.parametrize(
    "pose",
    [CubePose(0.0, 0.0, 0.0), CubePose(0.05, -0.07, 0.6), CubePose(-0.399, 0.399, -1.2)],
    ids=str,
)
def test_set_cube_pose_appears_in_observation(env: LiftEnv, pose: CubePose) -> None:
    env.step(action(GRIPPER_OPEN))
    env.set_cube_pose(pose)
    obs = env.observe()
    position = [pose.x, pose.y, 0.8 + env.hidden_cube.half_size_m[2]]
    np.testing.assert_allclose(obs["cube_pos"], position, rtol=0, atol=1e-9)
    # xyzw for a rotation about z: (0, 0, sin(yaw/2), cos(yaw/2)); yaw 0.6 gives 0.29552, 0.95534
    quat = [0.0, 0.0, math.sin(pose.yaw / 2), math.cos(pose.yaw / 2)]
    np.testing.assert_allclose(obs["cube_quat"], quat, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        obs["gripper_to_cube_pos"], obs["cube_pos"] - obs["robot0_eef_pos"], rtol=0, atol=1e-9
    )


def test_set_cube_pose_clears_velocity_and_warmstart_inputs(env: LiftEnv) -> None:
    dof = env.model.joint("cube_joint0").dofadr[0]
    env.data.qvel[dof : dof + 6] = 0.5
    env.set_cube_pose(CubePose(0.0, 0.0, 0.0))
    np.testing.assert_array_equal(env.data.qvel[dof : dof + 6], np.zeros(6))
    first = env.data.qacc.copy()
    # A stale warm start must not reach the solver: the same pose gives the same accelerations.
    env.data.qacc_warmstart[:] = 1e3
    env.set_cube_pose(CubePose(0.0, 0.0, 0.0))
    np.testing.assert_array_equal(env.data.qacc, first)
