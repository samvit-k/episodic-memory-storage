"""Checklist 5.1: the context holds only allowed fields, and the schedule is fixed by the seed."""

import ast
import dataclasses
import inspect
import json
import math
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lift_helpers import (
    GRASPS,
    NUMERIC_FIELDS,
    OTHER_SEED,
    PURE_SEEDS,
    REGIMES,
    SEED,
    expected_plan,
    expected_poses,
    observation,
)

import episodic_memory
from episodic_memory import Context, ValidationError
from episodic_memory.adapters.lift.context import build_context
from episodic_memory.adapters.lift.env import CubePose, LiftEnv, make_lift_env
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA, to_core_candidates
from episodic_memory.adapters.lift.physics import matte_regime, reset_attempt
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.evaluation import scheduler
from episodic_memory.evaluation.scheduler import (
    calibration_schedule,
    online_schedule,
    pose_sequence_id,
    regime_schedule_id,
)

PACKAGE = Path(episodic_memory.__file__).parent
SHA = "0123456789abcdef" * 4

# --- Context -------------------------------------------------------------------------------------


def test_context_has_exactly_the_listed_fields_with_hand_computed_values() -> None:
    context = build_context(observation(0.012, -0.02, 0.78), "glossy", ["success"])
    assert dict(context.numeric) == pytest.approx(
        {
            "cube_x_m": 0.012,
            "cube_y_m": -0.02,
            "gripper_x_m": -0.1,
            "gripper_y_m": 0.01,
            "gripper_z_m": 1.0,
            "rel_x_m": 0.112,  # 0.012 - (-0.1), cube minus gripper
            "rel_y_m": -0.03,  # -0.02 - 0.01
            "cube_yaw_sin": 0.703279,  # sin 0.78, just under pi/4
            "cube_yaw_cos": 0.710914,
            "gripper_width_m": 0.07,  # 0.03 - (-0.04)
        },
        abs=1e-6,
    )
    assert set(context.numeric) == NUMERIC_FIELDS
    assert dict(context.categorical) == {"finish": "glossy"}
    assert context.recent_outcomes == ("success",)


@pytest.mark.parametrize("yaw", [-math.pi / 4, -0.3, 0.0, math.pi / 4])
def test_yaw_from_an_upright_xyzw_quaternion(yaw: float) -> None:
    numeric = build_context(observation(yaw=yaw), "matte", ()).numeric
    assert numeric["cube_yaw_sin"] == pytest.approx(math.sin(yaw), abs=1e-12)
    assert numeric["cube_yaw_cos"] == pytest.approx(math.cos(yaw), abs=1e-12)


def test_yaw_uses_the_stated_formula_for_a_tilted_cube() -> None:
    # q = (0.1, 0.2, 0.3, w), w = sqrt(1 - 0.14) = 0.927362.
    # s = 2(0.02 + 0.3 w) = 0.596417, c = 1 - 2(0.04 + 0.09) = 0.74, |(s, c)| = 0.950428.
    quat = np.array([0.1, 0.2, 0.3, math.sqrt(0.86)])
    numeric = build_context(observation(cube_quat=quat), "matte", ()).numeric
    assert numeric["cube_yaw_sin"] == pytest.approx(0.627525, abs=1e-6)
    assert numeric["cube_yaw_cos"] == pytest.approx(0.778597, abs=1e-6)


def test_cube_z_and_every_unlisted_key_are_ignored() -> None:
    reference = build_context(observation(), "matte", ["success"])
    changes: list[dict[str, Any]] = [
        {"cube_pos": np.array([0.012, -0.02, 0.9])},
        {"object-state": np.full(10, 7.0)},
        {"gripper_to_cube_pos": np.zeros(3)},
        {"hidden_mass": np.array([1.2])},
    ]
    for change in changes:
        assert build_context(observation(**change), "matte", ["success"]) == reference, change
    only_four = {
        key: observation()[key]
        for key in ("cube_pos", "cube_quat", "robot0_eef_pos", "robot0_gripper_qpos")
    }
    assert build_context(only_four, "matte", ["success"]) == reference


def test_history_keeps_the_last_five_oldest_first() -> None:
    labels = ["timeout", "collision", "success", "slip_during_lift", "success", "missed_grasp"]
    for count in range(len(labels) + 1):
        context = build_context(observation(), "matte", labels[:count])
        assert context.recent_outcomes == tuple(labels[max(0, count - 5) : count])
    assert build_context(observation(), "matte", ()).recent_outcomes == ()


@pytest.mark.parametrize(
    ("key", "shape"),
    [("cube_pos", 3), ("cube_quat", 4), ("robot0_eef_pos", 3), ("robot0_gripper_qpos", 2)],
)
def test_bad_observations_are_rejected(key: str, shape: int) -> None:
    missing = observation()
    del missing[key]
    bad = [missing]
    bad += [observation(**{key: np.zeros(s)}) for s in ((), shape - 1, shape + 1, (shape, 1))]
    for value in (math.nan, math.inf, -math.inf):
        array = observation()[key].copy()
        array[0] = value
        bad.append(observation(**{key: array}))
    for observed in bad:
        with pytest.raises(ValidationError):
            build_context(observed, "matte", ())


@pytest.mark.parametrize("finish", ["", "Matte", "satin", "glossy "])
def test_unknown_finish_is_rejected(finish: str) -> None:
    with pytest.raises(ValidationError):
        build_context(observation(), finish, ())


def test_out_of_range_values_are_not_clipped_and_fail_in_the_encoder() -> None:
    context = build_context(observation(x=0.4), "matte", ())
    assert context.numeric["rel_x_m"] == pytest.approx(0.5)  # the schema allows 0.20
    with pytest.raises(ValidationError):
        FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(context, to_core_candidates(GRASPS)[0])


# --- Context from the real environment -----------------------------------------------------------


@pytest.fixture(scope="module")
def envs() -> Iterator[dict[int, LiftEnv]]:
    made = {seed: make_lift_env(seed) for seed in (SEED, OTHER_SEED)}
    yield made
    for env in made.values():
        env.close()


def reset_context(env: LiftEnv, finish: str, pose: Any) -> Context:
    from episodic_memory.adapters.lift.regimes import load_lift_setup

    matte = matte_regime(env.hidden_cube)
    regime = matte if finish == "matte" else load_lift_setup(REGIMES).glossy
    observed = reset_attempt(env, regime, CubePose(pose.x_m, pose.y_m, pose.yaw_rad))
    return build_context(observed, finish, ("success",))


@pytest.fixture(scope="module")
def poses() -> list[Any]:
    return [attempt.pose for attempt in online_schedule(SEED)[:5]]


def test_matte_and_glossy_contexts_differ_only_in_finish(
    envs: dict[int, LiftEnv], poses: list[Any]
) -> None:
    encoder = FeatureEncoder(LIFT_FEATURE_SCHEMA)
    for pose in poses:
        first, glossy, second = (
            reset_context(envs[SEED], finish, pose) for finish in ("matte", "glossy", "matte")
        )
        assert first == second
        assert first.numeric == glossy.numeric  # exactly, not approximately
        assert first.recent_outcomes == glossy.recent_outcomes
        assert (first.categorical["finish"], glossy.categorical["finish"]) == ("matte", "glossy")
        assert first.numeric["cube_x_m"] == pytest.approx(pose.x_m, abs=1e-9)
        assert first.numeric["cube_y_m"] == pytest.approx(pose.y_m, abs=1e-9)
        assert first.numeric["cube_yaw_sin"] == pytest.approx(math.sin(pose.yaw_rad), abs=1e-9)
        for candidate in to_core_candidates(GRASPS):
            changed = encoder.encode(first, candidate) != encoder.encode(glossy, candidate)
            names = {encoder.component_names[i] for i in np.flatnonzero(changed)}
            assert names == {"finish=matte", "finish=glossy"}


def test_context_does_not_reveal_the_cube_size(envs: dict[int, LiftEnv], poses: list[Any]) -> None:
    sizes = [env.hidden_cube.half_size_m for env in envs.values()]
    assert sizes[0] != sizes[1]
    for pose in poses:
        first, second = (reset_context(env, "matte", pose).numeric for env in envs.values())
        assert dict(first) == pytest.approx(dict(second), abs=1e-12, rel=0)


# --- Schedule ------------------------------------------------------------------------------------


def pose_tuple(attempt: Any) -> tuple[float, float, float]:
    return attempt.pose.x_m, attempt.pose.y_m, attempt.pose.yaw_rad


@pytest.mark.parametrize("seed", PURE_SEEDS)
def test_schedules_equal_the_stated_streams(seed: int) -> None:
    calibration, online = calibration_schedule(seed, GRASPS), online_schedule(seed)
    assert (len(calibration), len(online)) == (64, 80)  # 144 decisions
    assert [pose_tuple(a) for a in calibration] == expected_poses(seed, 10, 64)
    assert [pose_tuple(a) for a in online] == expected_poses(seed, 12, 80)
    assert [(a.finish, a.candidate_id) for a in calibration] == [
        (finish, candidate_id) for finish, _, candidate_id in expected_plan(seed)
    ]
    assert [a.finish for a in online] == (["matte"] * 20 + ["glossy"] * 20) * 2
    assert [a.block_index for a in online] == [b for b in (1, 2, 3, 4) for _ in range(20)]
    assert {a.block_index for a in calibration} == {0}
    assert {a.candidate_id for a in online} == {None}
    for attempts, phase in ((calibration, "calibration"), (online, "online")):
        assert [a.index for a in attempts] == list(range(len(attempts)))
        assert {(a.seed, a.phase) for a in attempts} == {(seed, phase)}
        for x, y, yaw in map(pose_tuple, attempts):
            assert abs(x) <= 0.03 and abs(y) <= 0.03 and abs(yaw) <= math.pi / 4
            assert {type(x), type(y), type(yaw)} == {float}


def test_schedule_depends_on_the_seed_alone() -> None:
    assert online_schedule(SEED) == online_schedule(SEED)
    assert calibration_schedule(SEED, GRASPS) == calibration_schedule(SEED, GRASPS)
    assert online_schedule(SEED) != online_schedule(OTHER_SEED)
    first, second = (calibration_schedule(s, GRASPS) for s in (SEED, OTHER_SEED))
    assert [a.candidate_id for a in first] != [a.candidate_id for a in second]
    assert [a.pose for a in first] != [a.pose for a in second]


@pytest.mark.parametrize("per_block", [1, 2, 7, 21])
def test_online_poses_do_not_depend_on_the_block_length(per_block: int) -> None:
    attempts = online_schedule(SEED, per_block)
    assert [pose_tuple(a) for a in attempts] == expected_poses(SEED, 12, 4 * per_block)
    finishes = [f for f in ("matte", "glossy", "matte", "glossy") for _ in range(per_block)]
    assert [a.finish for a in attempts] == finishes
    assert [a.block_index for a in attempts] == [b for b in (1, 2, 3, 4) for _ in range(per_block)]


def test_schedule_ids() -> None:
    assert pose_sequence_id(SEED) == "lift-poses-1/seed-1060"
    assert (
        regime_schedule_id(calibrated=True, attempts_per_block=20, regimes_sha256=SHA)
        == "lift-mgmg-1/calibration-64/block-20/regimes-01234567"
    )
    assert (
        regime_schedule_id(calibrated=False, attempts_per_block=2, regimes_sha256=SHA)
        == "lift-mgmg-1/calibration-0/block-2/regimes-01234567"
    )


def test_scheduler_signatures_and_fields_take_no_variant() -> None:
    functions = {
        name: list(inspect.signature(function).parameters)
        for name, function in inspect.getmembers(scheduler, inspect.isfunction)
        if function.__module__ == scheduler.__name__ and not name.startswith("_")
    }
    assert functions == {
        "calibration_schedule": ["seed", "candidates"],
        "online_schedule": ["seed", "attempts_per_block"],
        "pose_sequence_id": ["seed"],
        "regime_schedule_id": ["calibrated", "attempts_per_block", "regimes_sha256"],
    }
    # Neither carries physics, so a policy that is handed one learns nothing hidden.
    assert [f.name for f in dataclasses.fields(scheduler.Pose)] == ["x_m", "y_m", "yaw_rad"]
    assert [f.name for f in dataclasses.fields(scheduler.ScheduledAttempt)] == [
        "seed",
        "phase",
        "index",
        "block_index",
        "finish",
        "pose",
        "candidate_id",
    ]


@pytest.mark.parametrize("seed", [-1, True, 1060.0, "1060", None])
def test_invalid_seeds_are_rejected(seed: Any) -> None:
    for call in (
        lambda: online_schedule(seed),
        lambda: calibration_schedule(seed, GRASPS),
        lambda: pose_sequence_id(seed),
    ):
        with pytest.raises(ValidationError):
            call()


@pytest.mark.parametrize("per_block", [0, -1, True, 2.0, "2", None])
def test_invalid_block_lengths_are_rejected(per_block: Any) -> None:
    with pytest.raises(ValidationError):
        online_schedule(SEED, per_block)
    with pytest.raises(ValidationError):
        regime_schedule_id(calibrated=True, attempts_per_block=per_block, regimes_sha256=SHA)


def test_calibration_schedule_needs_candidates() -> None:
    with pytest.raises(ValidationError):
        calibration_schedule(SEED, ())


# --- Imports -------------------------------------------------------------------------------------

LIFT = "episodic_memory.adapters.lift"
SIMULATOR_FREE = (
    f"{LIFT}.context",
    "episodic_memory.evaluation.scheduler",
    "episodic_memory.policies.calibration",
    "episodic_memory.policies.finish_rule",
)
HIDDEN_MODULES = {
    f"{LIFT}.{name}" for name in ("regimes", "physics", "env", "executor", "outcome", "runner")
}


@pytest.mark.parametrize("module", SIMULATOR_FREE)
def test_agent_side_modules_load_no_simulator_and_no_hidden_physics(module: str) -> None:
    code = f"import json, sys, {module}; print(json.dumps(sorted(sys.modules)))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    loaded = set(json.loads(result.stdout))
    assert module in loaded
    assert not {name for name in loaded if name.split(".")[0] in ("robosuite", "mujoco")}
    assert not loaded & HIDDEN_MODULES


def test_only_the_regimes_module_reads_the_hidden_physics_file() -> None:
    naming, importing = set(), set()
    for path in PACKAGE.rglob("*.py"):
        source = path.read_text()
        name = path.relative_to(PACKAGE).as_posix()
        if "regimes.toml" in source:
            naming.add(name)
        for node in ast.walk(ast.parse(source)):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            if "tomllib" in modules:
                importing.add(name)
    assert importing == {"adapters/lift/regimes.py"}
    assert naming <= {"adapters/lift/regimes.py"}
