"""Checklist 3.1: the closed-loop phase controller.

Expected values come from the unpublished M3 specification. Every attempt here uses the matte regime
on seeds 1050-1059, except the slip exercise: compiled default mass at sliding friction 0.01. No
test may combine a sweep mass with a sweep friction, because the sweep must stay unseen.
"""

import ast
import dataclasses
import inspect
import itertools
import math
import tokenize
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
from numpy.typing import NDArray

from episodic_memory.adapters.lift import executor as executor_module
from episodic_memory.adapters.lift.env import CubePose, LiftEnv, Observation, make_lift_env
from episodic_memory.adapters.lift.executor import (
    ATTEMPT_STEP_LIMIT,
    LOST_CONTACT_STEPS,
    SUCCESS_HEIGHT_M,
    EndReason,
    Phase,
    Trajectory,
    execute,
    load_trajectory,
    save_trajectory,
)
from episodic_memory.adapters.lift.outcome import OutcomeLabel, label_attempt
from episodic_memory.adapters.lift.physics import PhysicsRegime, matte_regime, reset_attempt
from episodic_memory.policies.scripted_grasp import GraspParams, GraspSetting, propose

Array = NDArray[np.float64]

SEED = 1050
POSE = CubePose(0.01, -0.02, 0.3)
CANDIDATES = {c.candidate_id: c.params for c in propose(GraspSetting("A", 0.04, 4, 0.010, 12))}
STANDARD = CANDIDATES["standard_0"]
CAUTIOUS = CANDIDATES["cautious_0"]

OPEN_PHASES = (Phase.PREGRASP, Phase.ALIGN, Phase.DESCEND)
CLOSED_PHASES = (Phase.CLOSE, Phase.DWELL, Phase.LIFT, Phase.HOLD)
ORDER = [*OPEN_PHASES, *CLOSED_PHASES]
COLUMNS = {
    "desired_pos_m": 3,
    "eef_pos_m": 3,
    "cube_pos_m": 3,
    "desired_quat": 4,
    "eef_quat": 4,
    "action": 7,
}
FLAGS = ("left_contact", "right_contact", "collision")
SCALARS = ("cube_height_m", "gripper_width_m")

# Observations lag the joint state by one 2 ms substep, at most 0.5 mm.
LAG_M = 0.0005


@pytest.fixture(scope="module")
def env() -> Iterator[LiftEnv]:
    env = make_lift_env(SEED)
    yield env
    env.close()


def reset(env: LiftEnv, pose: CubePose = POSE) -> Observation:
    return reset_attempt(env, matte_regime(env.hidden_cube), pose)


def attempt(env: LiftEnv, params: GraspParams, pose: CubePose = POSE) -> Trajectory:
    return execute(env, reset(env, pose), params)


@pytest.fixture(scope="module")
def standard(env: LiftEnv) -> Trajectory:
    return attempt(env, STANDARD)


@pytest.fixture(scope="module")
def cautious(env: LiftEnv) -> Trajectory:
    return attempt(env, CAUTIOUS)


def rows(trajectory: Trajectory, phase: Phase) -> NDArray[np.intp]:
    return np.flatnonzero([p is phase for p in trajectory.phase])


def phases(trajectory: Trajectory) -> list[Phase]:
    return [phase for phase, _ in itertools.groupby(trajectory.phase)]


def both(trajectory: Trajectory) -> NDArray[np.bool_]:
    return trajectory.left_contact & trajectory.right_contact


def matrix(quat: Array) -> Array:
    """Rotation matrix of an xyzw quaternion."""
    x, y, z, w = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def turn(start: Array, end: Array) -> Array:
    """World-frame rotation vector from one xyzw quaternion to another."""
    relative = matrix(end) @ matrix(start).T
    axis = np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    )
    sine = float(np.linalg.norm(axis)) / 2
    angle = math.atan2(sine, (float(np.trace(relative)) - 1) / 2)
    return axis / 2 if sine < 1e-9 else axis / (2 * sine) * angle


def closing_angle(env: LiftEnv) -> float:
    """World angle of the line through the two pads, read from the simulator, in [0, pi)."""
    left, right = (env.data.geom_xpos[geom] for geom in env.pad_geom_ids)
    return math.atan2(right[1] - left[1], right[0] - left[0]) % math.pi


def touching(env: LiftEnv) -> tuple[bool, bool]:
    """Left and right cube contact, read from the simulator independently of the executor."""
    found = []
    for finger, pad in zip((1, 2), env.pad_geom_ids, strict=True):
        geoms = {pad, env.model.geom(f"gripper0_right_finger{finger}_collision").id}
        pairs = [
            {int(c.geom1), int(c.geom2)}
            for c in (env.data.contact[i] for i in range(env.data.ncon))
        ]
        found.append(any(env.cube_geom_id in pair and pair & geoms for pair in pairs))
    return found[0], found[1]


def put_cube(env: LiftEnv, position: Array) -> Observation:
    """Move the cube anywhere at rest, keeping its orientation."""
    joint = env.model.joint("cube_joint0")
    qpos, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
    env.data.qpos[qpos : qpos + 3] = position
    env.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)
    return env.observe()


def alter_action(
    monkeypatch: pytest.MonkeyPatch, env: LiftEnv, change: Callable[[Array], None]
) -> None:
    """Let the robot receive something other than what the executor commanded."""
    real = env.step

    def step(action: Array) -> Observation:
        received = np.array(action)
        change(received)
        return real(received)

    monkeypatch.setattr(env, "step", step)


def after_step(
    monkeypatch: pytest.MonkeyPatch,
    env: LiftEnv,
    change: Callable[[Array, Observation], Observation],
) -> None:
    """Change the simulator state after a step, before the executor sees the result."""
    real = env.step
    monkeypatch.setattr(env, "step", lambda action: change(action, real(action)))


def assert_failed(trajectory: Trajectory, reason: EndReason, last_phase: Phase) -> None:
    assert trajectory.end_reason is reason
    assert trajectory.final_phase is Phase.FAILED
    assert trajectory.phase[-1] is last_phase
    assert phases(trajectory) == ORDER[: ORDER.index(last_phase) + 1]


# Contract


def test_constants_and_names() -> None:
    # The step limit is every phase at its own limit: 80+40+60+20+30+250+20 = 500.
    assert (SUCCESS_HEIGHT_M, LOST_CONTACT_STEPS, ATTEMPT_STEP_LIMIT) == (0.04, 3, 500)
    assert [p.name for p in Phase] == [
        *("PREGRASP", "ALIGN", "DESCEND", "CLOSE", "DWELL", "LIFT", "HOLD", "DONE", "FAILED")
    ]
    assert {r.name for r in EndReason} == {
        *("COMPLETED", "COLLISION", "PREGRASP_TIMEOUT", "ALIGN_TIMEOUT", "DESCEND_TIMEOUT"),
        *("LIFT_TIMEOUT", "NO_GRASP", "CONTACT_LOST", "CUBE_NOT_RAISED"),
    }
    for member in (*Phase, *EndReason):
        assert member.value == member.name.lower()


def test_source_does_not_use_hidden_physics() -> None:
    """Identifiers, imports and string literals only; comments and docstrings may explain."""
    path = inspect.getsourcefile(executor_module)
    assert path is not None
    with tokenize.open(path) as file:
        tree = ast.parse(file.read())
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    words: set[str] = set()
    for node in ast.walk(tree):
        if id(node) in docstrings:
            continue
        for name in ("id", "attr", "arg", "name", "asname", "module", "value"):
            value = getattr(node, name, None)
            if isinstance(value, str):
                words.add(value.lower())
    forbidden = ("physics", "hidden", "mass", "inertia", "friction", "priority")
    assert [w for w in sorted(words) if any(f in w for f in forbidden)] == []


# A complete attempt


@pytest.mark.parametrize("name", ["standard", "cautious"])
def test_matte_attempt_completes_every_phase_in_order(
    name: str, request: pytest.FixtureRequest
) -> None:
    trajectory: Trajectory = request.getfixturevalue(name)
    assert phases(trajectory) == ORDER
    assert trajectory.final_phase is Phase.DONE
    assert trajectory.end_reason is EndReason.COMPLETED
    assert not trajectory.collision.any()
    assert len(trajectory.phase) <= ATTEMPT_STEP_LIMIT
    assert label_attempt(trajectory).label == OutcomeLabel.SUCCESS


def test_every_row_is_filled(standard: Trajectory) -> None:
    count = len(standard.phase)
    assert count > 0
    for name, width in COLUMNS.items():
        column = getattr(standard, name)
        assert column.shape == (count, width), name
        assert column.dtype == np.float64 and np.isfinite(column).all(), name
    for name in FLAGS:
        column = getattr(standard, name)
        assert column.shape == (count,) and column.dtype == np.bool_, name
    for name in SCALARS:
        column = getattr(standard, name)
        assert column.shape == (count,), name
        assert column.dtype == np.float64 and np.isfinite(column).all(), name
    for name in ("desired_quat", "eef_quat"):
        np.testing.assert_allclose(np.linalg.norm(getattr(standard, name), axis=1), 1, atol=1e-6)
    assert standard.params == STANDARD


def test_the_last_row_is_the_state_after_the_last_action(env: LiftEnv) -> None:
    trajectory = attempt(env, STANDARD)
    now = env.observe()
    np.testing.assert_allclose(trajectory.eef_pos_m[-1], now["robot0_eef_pos"], atol=1e-9)
    np.testing.assert_allclose(trajectory.cube_pos_m[-1], now["cube_pos"], atol=1e-9)
    np.testing.assert_allclose(trajectory.eef_quat[-1], now["robot0_eef_quat_site"], atol=1e-9)
    height = now["cube_pos"][2] - env.table_height_m
    assert trajectory.cube_height_m[-1] == pytest.approx(height, abs=1e-9)
    left, right = now["robot0_gripper_qpos"]
    assert trajectory.gripper_width_m[-1] == pytest.approx(left - right, abs=1e-9)
    assert (trajectory.left_contact[-1], trajectory.right_contact[-1]) == touching(env)


@pytest.mark.parametrize("name", ["standard", "cautious"])
def test_actions_are_clipped_and_the_gripper_is_binary(
    name: str, request: pytest.FixtureRequest
) -> None:
    trajectory: Trajectory = request.getfixturevalue(name)
    assert np.abs(trajectory.action).max() <= 1.0
    expected = [-1.0 if phase in OPEN_PHASES else 1.0 for phase in trajectory.phase]
    np.testing.assert_array_equal(trajectory.action[:, 6], expected)


def test_first_action_is_the_clipped_pose_error(env: LiftEnv) -> None:
    observation = reset(env, CubePose(0.0, 0.0, 0.0))
    start = observation["robot0_eef_pos"].copy()
    target = observation["cube_pos"] + [0.0, 0.0, STANDARD.approach_height_m]
    trajectory = execute(env, observation, STANDARD)
    # The gripper starts near (-0.10, 0, 1.01), so x clips to +1 and z to -1.
    expected = np.clip((target - start) / 0.05, -1, 1)
    assert (expected[0], expected[2]) == (1.0, -1.0)
    np.testing.assert_allclose(trajectory.action[0, :3], expected, atol=1e-9)
    # PREGRASP keeps the reset yaw.
    np.testing.assert_allclose(trajectory.action[0, 3:6], 0, atol=1e-6)


# Approach, yaw and offsets


def test_position_and_yaw_errors_are_reduced(env: LiftEnv) -> None:
    observation = reset(env)
    start_quat = observation["robot0_eef_quat_site"].copy()
    cube = observation["cube_pos"].copy()
    trajectory = execute(env, observation, STANDARD)

    above = cube + [0.0, 0.0, STANDARD.approach_height_m]
    pregrasp = rows(trajectory, Phase.PREGRASP)
    error = np.linalg.norm(trajectory.eef_pos_m - above, axis=1)
    assert error[pregrasp[0]] > 0.05
    assert error[pregrasp[-1]] <= 0.005 + LAG_M
    assert trajectory.gripper_width_m[pregrasp[-1]] > 0.07

    # The closing axis starts along world y, so the turn is the cube yaw: 0.3 rad.
    align = rows(trajectory, Phase.ALIGN)
    turned = [turn(start_quat, quat) for quat in trajectory.eef_quat]
    assert abs(turned[pregrasp[-1]][2]) <= 0.02
    np.testing.assert_allclose(turned[align[-1]], [0, 0, 0.3], atol=0.021)
    assert error[align[-1]] <= 0.003 + LAG_M
    # First ALIGN command: 0.3 / 0.5 = 0.6 about world z, less what PREGRASP drifted.
    assert trajectory.action[align[0], 5] == pytest.approx(0.6, abs=0.05)

    descend = rows(trajectory, Phase.DESCEND)
    assert np.linalg.norm(trajectory.eef_pos_m[descend[-1]] - cube) <= 0.003 + LAG_M


@pytest.mark.parametrize(
    ("cube_yaw", "yaw_rad", "expected"),
    [
        (0.0, 0.0, 0.0),
        (-0.3, 0.15, -0.15),
        # 1.0 rad is more than an eighth of a turn, so the other pair of faces is nearer.
        (0.7, 0.3, 1.0 - math.pi / 2),
        (-0.7, -0.3, math.pi / 2 - 1.0),
    ],
)
def test_gripper_turns_to_the_nearest_quarter(
    env: LiftEnv, cube_yaw: float, yaw_rad: float, expected: float
) -> None:
    observation = reset(env, CubePose(0.0, 0.0, cube_yaw))
    assert closing_angle(env) == pytest.approx(math.pi / 2, abs=0.01)  # world y
    start_quat = observation["robot0_eef_quat_site"].copy()
    trajectory = execute(env, observation, dataclasses.replace(STANDARD, yaw_rad=yaw_rad))
    last = rows(trajectory, Phase.DESCEND)[-1]
    np.testing.assert_allclose(
        turn(start_quat, trajectory.eef_quat[last]), [0, 0, expected], atol=0.03
    )


def test_offsets_move_the_grasp_in_the_grasp_frame(env: LiftEnv) -> None:
    """offset_x is along the pad width, offset_y along the closing axis.

    The specification leaves the sign of the closing axis open, so only opposite signs are compared.
    """
    # Closing axis: world y turned by the cube yaw, 0.3 rad.
    angle = math.pi / 2 + 0.3
    closing = np.array([math.cos(angle), math.sin(angle)])
    width = np.array([-math.sin(angle), math.cos(angle)])
    measured = {}
    for candidate_id in ("offset_0", "offset_1", "offset_2"):
        observation = reset(env)
        cube = observation["cube_pos"][:2].copy()
        trajectory = execute(env, observation, CANDIDATES[candidate_id])
        shift = trajectory.eef_pos_m[rows(trajectory, Phase.DESCEND)[-1], :2] - cube
        measured[candidate_id] = (float(shift @ width), float(shift @ closing))
    tolerance = 0.003 + LAG_M
    for candidate_id in ("offset_0", "offset_1"):
        assert abs(measured[candidate_id][0]) == pytest.approx(0.008, abs=tolerance)
        assert abs(measured[candidate_id][1]) <= tolerance
    assert measured["offset_0"][0] * measured["offset_1"][0] < 0
    assert abs(measured["offset_2"][0]) <= tolerance
    assert abs(measured["offset_2"][1]) == pytest.approx(0.008, abs=tolerance)


def test_descend_command_is_limited_by_the_descend_speed(standard: Trajectory) -> None:
    z = standard.action[rows(standard, Phase.DESCEND), 2]
    # 0.04 m per step / 0.05 m action scale = 0.8
    assert z[0] == pytest.approx(-0.8, abs=1e-9)
    assert z.min() >= -0.8 - 1e-9


# Close, dwell, lift and hold


@pytest.mark.parametrize("name", ["standard", "cautious"])
def test_dwell_begins_after_both_contacts(name: str, request: pytest.FixtureRequest) -> None:
    trajectory: Trajectory = request.getfixturevalue(name)
    contacts = both(trajectory)
    close = rows(trajectory, Phase.CLOSE)
    assert 1 < len(close) <= 20
    assert contacts[close].tolist() == [False] * (len(close) - 1) + [True]
    dwell = rows(trajectory, Phase.DWELL)
    assert len(dwell) == trajectory.params.close_dwell_steps
    assert contacts[dwell[-1]]
    assert not (trajectory.left_contact | trajectory.right_contact)[: close[0]].any()


@pytest.mark.parametrize(("name", "z"), [("standard", 0.8), ("cautious", 0.2)])
def test_lift_command_is_constant(name: str, z: float, request: pytest.FixtureRequest) -> None:
    """0.04 / 0.05 = 0.8 and 0.010 / 0.05 = 0.2, with no taper near the top."""
    trajectory: Trajectory = request.getfixturevalue(name)
    lift = rows(trajectory, Phase.LIFT)
    np.testing.assert_allclose(trajectory.action[lift, 2], z, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["standard", "cautious"])
def test_lift_ends_at_the_lift_height(name: str, request: pytest.FixtureRequest) -> None:
    trajectory: Trajectory = request.getfixturevalue(name)
    lift = rows(trajectory, Phase.LIFT)
    rise = trajectory.eef_pos_m[lift, 2] - trajectory.eef_pos_m[lift[0] - 1, 2]
    # Measured from the last DWELL row, which may be 3 mm from the grasp point.
    assert rise[-1] >= 0.06 - 0.003 - LAG_M
    assert rise[-2] < 0.06 + 0.003 + LAG_M


@pytest.mark.parametrize("name", ["standard", "cautious"])
def test_hold_runs_for_its_steps_above_the_height(
    name: str, request: pytest.FixtureRequest
) -> None:
    trajectory: Trajectory = request.getfixturevalue(name)
    hold = rows(trajectory, Phase.HOLD)
    assert len(hold) == trajectory.params.hold_steps == 20
    assert trajectory.cube_height_m[hold].min() > 0.04
    assert both(trajectory)[hold[-1]]


def test_standard_rises_faster_than_cautious(standard: Trajectory, cautious: Trajectory) -> None:
    fast, slow = rows(standard, Phase.LIFT), rows(cautious, Phase.LIFT)
    # Commanded speeds differ by 4, so the slow lift must take at least twice as long.
    assert 2 * len(fast) < len(slow)

    def speed(trajectory: Trajectory, lift: NDArray[np.intp]) -> float:
        return float(np.diff(trajectory.eef_pos_m[lift, 2]).mean())

    assert speed(standard, fast) > 2 * speed(cautious, slow) > 0
    assert len(standard.phase) < len(cautious.phase)


# Timeouts


def freeze_arm(action: Array) -> None:
    action[:6] = 0.0


def keep_gripper_closed(action: Array) -> None:
    action[6] = 1.0


def block_rotation(action: Array) -> None:
    action[3:6] = 0.0


@pytest.mark.parametrize(
    ("change", "reason", "phase", "limit"),
    [
        (freeze_arm, EndReason.PREGRASP_TIMEOUT, Phase.PREGRASP, 80),
        (keep_gripper_closed, EndReason.PREGRASP_TIMEOUT, Phase.PREGRASP, 80),
        (block_rotation, EndReason.ALIGN_TIMEOUT, Phase.ALIGN, 40),
    ],
)
def test_pregrasp_and_align_time_out(
    env: LiftEnv,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Array], None],
    reason: EndReason,
    phase: Phase,
    limit: int,
) -> None:
    observation = reset(env)
    alter_action(monkeypatch, env, change)
    trajectory = execute(env, observation, STANDARD)
    assert_failed(trajectory, reason, phase)
    assert len(rows(trajectory, phase)) == limit
    assert label_attempt(trajectory).label == OutcomeLabel.TIMEOUT


def test_descend_times_out(env: LiftEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    observation = reset(env)
    floor = float(observation["cube_pos"][2]) + 0.07  # below the approach, above the grasp

    def stop_above_the_cube(action: Array) -> None:
        if env.observe()["robot0_eef_pos"][2] < floor:
            action[2] = max(action[2], 0.0)

    alter_action(monkeypatch, env, stop_above_the_cube)
    trajectory = execute(env, observation, STANDARD)
    assert_failed(trajectory, EndReason.DESCEND_TIMEOUT, Phase.DESCEND)
    assert len(rows(trajectory, Phase.DESCEND)) == 60


def test_lift_times_out(env: LiftEnv) -> None:
    # 250 steps of at most 0.0001 m rise at most 0.025 m of the 0.06 m needed.
    trajectory = attempt(env, dataclasses.replace(STANDARD, lift_speed_m=0.0001))
    assert_failed(trajectory, EndReason.LIFT_TIMEOUT, Phase.LIFT)
    assert len(rows(trajectory, Phase.LIFT)) == 250
    assert label_attempt(trajectory).label == OutcomeLabel.TIMEOUT


# Failed grasps


def test_closing_on_nothing_is_no_grasp(env: LiftEnv) -> None:
    observation = reset(env)
    env.set_cube_pose(CubePose(0.25, 0.25, 0.0))  # after the targets were observed
    trajectory = execute(env, observation, STANDARD)
    assert_failed(trajectory, EndReason.NO_GRASP, Phase.CLOSE)
    assert len(rows(trajectory, Phase.CLOSE)) == 20
    assert label_attempt(trajectory).label == OutcomeLabel.MISSED_GRASP


def test_losing_the_cube_in_the_dwell_is_no_grasp(
    env: LiftEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    observation = reset(env)
    seen = 0

    def remove_after_first_dwell_row(_: Array, result: Observation) -> Observation:
        nonlocal seen
        seen += all(touching(env))
        return put_cube(env, np.array([0.25, 0.25, 0.83])) if seen == 2 else result

    after_step(monkeypatch, env, remove_after_first_dwell_row)
    trajectory = execute(env, observation, STANDARD)
    assert_failed(trajectory, EndReason.NO_GRASP, Phase.DWELL)
    assert len(rows(trajectory, Phase.DWELL)) == 4  # the dwell still runs in full
    assert label_attempt(trajectory).label == OutcomeLabel.MISSED_GRASP


# Collisions


def assert_collision(trajectory: Trajectory, phase: Phase) -> None:
    assert_failed(trajectory, EndReason.COLLISION, phase)
    assert trajectory.collision.tolist() == [False] * (len(trajectory.phase) - 1) + [True]
    assert label_attempt(trajectory).label == OutcomeLabel.COLLISION


def test_touching_the_table_is_a_collision(env: LiftEnv) -> None:
    observation = reset(env)
    env.set_cube_pose(CubePose(0.25, 0.25, 0.0))
    observation["cube_pos"][2] -= 0.05  # aim below the table top
    assert_collision(execute(env, observation, STANDARD), Phase.DESCEND)


def test_a_finger_on_the_cube_before_close_is_a_collision(env: LiftEnv) -> None:
    observation = reset(env, CubePose(0.0, 0.0, 0.0))
    # The open fingers are about 0.04 m either side of the target along world y.
    env.set_cube_pose(CubePose(0.0, 0.045, 0.0))
    trajectory = execute(env, observation, STANDARD)
    assert_collision(trajectory, Phase.DESCEND)
    assert trajectory.left_contact[-1] != trajectory.right_contact[-1]


def test_the_hand_on_the_cube_is_a_collision_in_any_phase(
    env: LiftEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fingers may touch the cube once closing starts. The hand never may."""
    observation = reset(env)
    hand = env.model.geom("gripper0_right_hand_collision").id
    seen = 0

    def raise_into_the_hand(_: Array, result: Observation) -> Observation:
        nonlocal seen
        seen += all(touching(env))
        return put_cube(env, env.data.geom_xpos[hand].copy()) if seen == 2 else result

    after_step(monkeypatch, env, raise_into_the_hand)
    assert_collision(execute(env, observation, STANDARD), Phase.DWELL)


# Contact loss


def longest_gap(trajectory: Trajectory) -> int:
    """Longest run of LIFT and HOLD rows without both contacts."""
    lost = [
        not contact
        for phase, contact in zip(trajectory.phase, both(trajectory), strict=True)
        if phase in (Phase.LIFT, Phase.HOLD)
    ]
    return max((len(list(run)) for missing, run in itertools.groupby(lost) if missing), default=0)


def test_slipping_ends_the_attempt_early(env: LiftEnv) -> None:
    regime = PhysicsRegime(env.hidden_cube.default_mass_kg, 0.01)
    trajectory = execute(env, reset_attempt(env, regime, POSE), STANDARD)
    assert_failed(trajectory, EndReason.CONTACT_LOST, Phase.LIFT)
    assert not both(trajectory)[-3:].any()
    assert longest_gap(trajectory) == 3
    assert label_attempt(trajectory).label == OutcomeLabel.SLIP_DURING_LIFT


def lift_one_finger(
    monkeypatch: pytest.MonkeyPatch, env: LiftEnv, side: int, first: int, count: int
) -> None:
    """Pull one finger 3 mm off the cube after each of `count` LIFT rows from row `first`."""
    joint = env.model.joint(f"gripper0_right_finger_joint{side + 1}")
    outward = (0.003, -0.003)[side]  # width is the first finger position minus the second
    lifted = 0

    def pull(action: Array, result: Observation) -> Observation:
        nonlocal lifted
        lifted += bool(action[6] == 1.0 and action[2] == pytest.approx(0.8, abs=1e-12))
        if not first <= lifted < first + count:
            return result
        env.data.qpos[int(joint.qposadr[0])] += outward
        mujoco.mj_forward(env.model, env.data)
        return env.observe()

    after_step(monkeypatch, env, pull)


@pytest.mark.parametrize("side", [0, 1])
def test_losing_one_side_counts_as_contact_loss(
    env: LiftEnv, monkeypatch: pytest.MonkeyPatch, side: int
) -> None:
    observation = reset(env)
    lift_one_finger(monkeypatch, env, side, first=3, count=100)
    trajectory = execute(env, observation, STANDARD)
    assert_failed(trajectory, EndReason.CONTACT_LOST, Phase.LIFT)
    # Rows 1 and 2 hold; rows 3, 4 and 5 lose one side.
    assert len(rows(trajectory, Phase.LIFT)) == 5
    contacts = (trajectory.left_contact, trajectory.right_contact)
    assert contacts[1 - side][-3:].all() and not contacts[side][-3:].any()


def test_two_rows_of_lost_contact_do_not_end_the_attempt(
    env: LiftEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    observation = reset(env)
    lift_one_finger(monkeypatch, env, 0, first=3, count=2)
    trajectory = execute(env, observation, STANDARD)
    assert longest_gap(trajectory) == 2
    assert trajectory.phase[-1] is Phase.HOLD


def test_a_cube_left_low_at_hold_is_not_raised(
    env: LiftEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cube leaves on the first HOLD row, so height ends the attempt before contact can."""
    observation = reset(env)
    lifting = False

    def remove_on_first_hold_row(action: Array, result: Observation) -> Observation:
        nonlocal lifting
        lift_row = bool(action[6] == 1.0 and action[2] == pytest.approx(0.8, abs=1e-12))
        lost, lifting = lifting and not lift_row, lift_row
        return put_cube(env, np.array([0.25, 0.25, 0.83])) if lost else result

    after_step(monkeypatch, env, remove_on_first_hold_row)
    trajectory = execute(env, observation, STANDARD)
    assert_failed(trajectory, EndReason.CUBE_NOT_RAISED, Phase.HOLD)
    assert len(rows(trajectory, Phase.HOLD)) == 1
    assert label_attempt(trajectory).label == OutcomeLabel.DROP_AFTER_LIFT


# Hidden values, repeatability and storage


def assert_identical(actual: Trajectory, expected: Trajectory) -> None:
    for field in dataclasses.fields(Trajectory):
        a, b = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(b, np.ndarray):
            assert a.dtype == b.dtype, field.name
            np.testing.assert_array_equal(a, b, err_msg=field.name)
        else:
            assert a == b, field.name


def test_runs_without_the_hidden_cube(
    env: LiftEnv, monkeypatch: pytest.MonkeyPatch, standard: Trajectory
) -> None:
    observation = reset(env)
    monkeypatch.delattr(env, "hidden_cube")
    assert_identical(execute(env, observation, STANDARD), standard)


def test_same_seed_gives_an_identical_trajectory(standard: Trajectory) -> None:
    """A new environment, whose first attempt is another one, repeats the shared one exactly."""
    other = make_lift_env(SEED)
    try:
        attempt(other, CAUTIOUS, CubePose(-0.02, 0.01, -0.5))
        assert_identical(attempt(other, STANDARD), standard)
    finally:
        other.close()


def test_npz_round_trip(standard: Trajectory, tmp_path: Path) -> None:
    path = tmp_path / "attempt.npz"
    save_trajectory(standard, path)
    assert list(tmp_path.iterdir()) == [path]  # no temporary file is left
    loaded = load_trajectory(path)
    assert_identical(loaded, standard)
    assert all(isinstance(phase, Phase) for phase in loaded.phase)
    assert isinstance(loaded.final_phase, Phase) and isinstance(loaded.end_reason, EndReason)
    for field in dataclasses.fields(GraspParams):
        saved, original = getattr(loaded.params, field.name), getattr(standard.params, field.name)
        assert type(saved) is type(original), field.name
    with np.load(path, allow_pickle=False) as arrays:  # raises if anything was pickled
        assert all(arrays[name].dtype != object for name in arrays.files)


def test_a_failed_write_keeps_the_earlier_file(
    standard: Trajectory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "attempt.npz"
    save_trajectory(standard, path)

    def fail(file: Any, *_: Any, **__: Any) -> None:
        if hasattr(file, "write"):
            file.write(b"partial")
        else:
            Path(file).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    monkeypatch.setattr(np, "savez_compressed", fail)
    with pytest.raises(OSError, match="disk full"):
        save_trajectory(standard, path)
    assert_identical(load_trajectory(path), standard)
