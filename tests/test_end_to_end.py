"""Checklist 5.3: the attempt loop, first through the runner's seams, then in the simulator.

The seam tests replace only the simulator calls, so real rankings and real databases are checked.
"""

import dataclasses
import hashlib
import json
import math
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
from lift_helpers import (
    FAILURES,
    FAKE_CUBE,
    FAMILIES,
    GRASP_BY_ID,
    GRASPS,
    MEMORY_VARIANTS,
    NUMERIC_FIELDS,
    OTHER_SEED,
    REGIMES,
    ROOT,
    SEED,
    VARIANTS,
    FakeLift,
    every_label,
    expected_plan,
    expected_poses,
    make_executor_trajectory,
    make_result,
)
from memory_helpers import file_hashes, rows, table_contents

from episodic_memory import (
    ConfigMismatchError,
    EpisodicMemory,
    MemoryConfig,
    SelectionError,
    SelectorSource,
    ValidationError,
)
from episodic_memory.adapters.lift import executor
from episodic_memory.adapters.lift.env import CubePose, make_lift_env
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA, to_core_candidates
from episodic_memory.adapters.lift.outcome import OutcomeLabel
from episodic_memory.adapters.lift.physics import PhysicsRegime, matte_regime, reset_attempt
from episodic_memory.adapters.lift.regimes import LiftSetup, load_lift_setup
from episodic_memory.adapters.lift.runner import (
    ExecutedAttempt,
    make_eval_metadata,
    make_run_config,
    record_attempt,
    replay_calibration,
    run_condition,
    simulate_calibration,
    to_core_outcome,
    to_core_trajectory,
)
from episodic_memory.evaluation.scheduler import calibration_schedule, online_schedule
from episodic_memory.policies.calibration import CalibrationCoverageError
from episodic_memory.storage.sqlite_store import check_store

BANDWIDTH = 0.5  # a test value, not the M6 choice
PER_BLOCK = 2
CORE = to_core_candidates(GRASPS)
ATTEMPT = ["reset", "context", "rerank", "execute", "label", "record"]
Calibration = tuple[ExecutedAttempt, ...]


@pytest.fixture(scope="module")
def setup() -> LiftSetup:
    return load_lift_setup(REGIMES)


def run_config(variant: str, setup: LiftSetup, **changes: Any) -> MemoryConfig:
    values: dict[str, Any] = {
        "experiment_id": "m5-test",
        "bandwidth": BANDWIDTH if variant in MEMORY_VARIANTS else None,
        "attempts_per_block": PER_BLOCK,
    }
    seed = changes.pop("seed", SEED)
    return make_run_config(variant, seed, setup, **(values | changes))


def decisions(path: Path) -> list[dict[str, Any]]:
    return rows(path, "SELECT * FROM decisions ORDER BY decision_id")


def audits(path: Path) -> list[dict[str, Any]]:
    return rows(path, "SELECT * FROM audit_entries ORDER BY decision_id")


def without_clock(table: list[dict[str, Any]], *more: str) -> list[dict[str, Any]]:
    dropped = {"created_at", "latency_ms", *more}
    return [{key: value for key, value in row.items() if key not in dropped} for row in table]


def stored_arrays(path: Path, row: dict[str, Any]) -> dict[str, Any]:
    with np.load(path.parent / row["trajectory_path"], allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def assert_same_arrays(first: dict[str, Any], second: dict[str, Any]) -> None:
    assert first.keys() == second.keys()
    for name, array in first.items():
        assert array.dtype == second[name].dtype, name
        assert np.array_equal(array, second[name]), name


def assert_same_trajectory(first: executor.Trajectory, second: executor.Trajectory) -> None:
    for field in dataclasses.fields(executor.Trajectory):
        a, b = getattr(first, field.name), getattr(second, field.name)
        assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b, field.name


def assert_history_is_the_previous_five_labels(table: list[dict[str, Any]]) -> None:
    labels = [row["outcome"] for row in table]
    for index, row in enumerate(table):
        recent = json.loads(row["context_json"])["recent_outcomes"]
        assert recent == labels[max(0, index - 5) : index], index


# --- Setup file ----------------------------------------------------------------------------------

VALID_SETUP: dict[str, dict[str, Any]] = {
    "matte": {"mass": "compiled_default", "sliding_friction": 1.0},
    "glossy": {"mass_kg": 1.2, "sliding_friction": 0.3},
    "grasp": {
        "name": "B",
        "standard_lift_speed_m": 0.05,
        "standard_dwell_steps": 2,
        "cautious_lift_speed_m": 0.0075,
        "cautious_dwell_steps": 15,
    },
}


def write_setup(path: Path, sections: dict[str, dict[str, Any]], version: str = "1") -> Path:
    lines = [f"schema_version = {version}"] if version else []
    for name, values in sections.items():
        lines += [f"[{name}]", *(f"{key} = {json.dumps(value)}" for key, value in values.items())]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_setup_holds_the_frozen_regimes(setup: LiftSetup, tmp_path: Path) -> None:
    assert setup.glossy == PhysicsRegime(1.2, 0.3)
    assert (setup.grasp.name, setup.grasp.standard_lift_speed_m) == ("B", 0.05)
    assert (setup.grasp.cautious_lift_speed_m, setup.grasp.cautious_dwell_steps) == (0.0075, 15)
    # The hash recorded for this file in artifacts/m6/final/run.json.
    assert setup.sha256 == "f2b2378a116f1be7ad8f517ee3412556ebc00efa93b401b1ed46d7e69376fc33"
    assert setup.regime("matte", FAKE_CUBE) == PhysicsRegime(0.09, 1.0)  # the compiled mass
    assert setup.regime("glossy", FAKE_CUBE) == PhysicsRegime(1.2, 0.3)

    path = write_setup(tmp_path / "other.toml", VALID_SETUP)
    other = load_lift_setup(path)
    assert (other.glossy, other.grasp) == (setup.glossy, setup.grasp)
    assert other.sha256 == hashlib.sha256(path.read_bytes()).hexdigest() != setup.sha256


def test_setup_errors(tmp_path: Path) -> None:
    path = tmp_path / "regimes.toml"
    with pytest.raises(OSError):
        load_lift_setup(path)
    path.write_text("schema_version = [")
    with pytest.raises(ValidationError):
        load_lift_setup(path)
    for version in ("", "0", "2", '"1"'):
        with pytest.raises(ValidationError):
            load_lift_setup(write_setup(path, VALID_SETUP, version))
    broken = [{k: v for k, v in VALID_SETUP.items() if k != name} for name in VALID_SETUP]
    for section, values in VALID_SETUP.items():
        for key in values:
            kept = {k: v for k, v in values.items() if k != key}
            broken.append(VALID_SETUP | {section: kept})
    for change in ({"mass": "0.09"}, {"mass": 0.09}, {"sliding_friction": 0.9}):
        broken.append(VALID_SETUP | {"matte": VALID_SETUP["matte"] | change})
    assert len(broken) == 3 + 9 + 3
    for sections in broken:
        with pytest.raises(ValidationError):
            load_lift_setup(write_setup(path, sections))


# --- Mapping to core types -----------------------------------------------------------------------


@pytest.mark.parametrize("label", list(OutcomeLabel))
def test_outcome_mapping(label: OutcomeLabel) -> None:
    result = dataclasses.replace(make_result(label), return_value=-0.25)
    outcome = to_core_outcome(result)
    assert outcome.label == label.value and type(outcome.label) is str
    # The graph fill relies on a failure type that repeats the label.
    assert outcome.failure_type == (None if label is OutcomeLabel.SUCCESS else label.value)
    assert outcome.return_value == -0.25  # raw, not clipped
    assert dict(outcome.measurements) == {
        "max_cube_height_m": result.max_cube_height_m,
        "grasp_established": float(result.grasp_established),
        "hold_steps": float(result.hold_steps),
    }


@pytest.mark.parametrize("success", [True, False])
def test_trajectory_mapping_loads_with_the_executor(success: bool, tmp_path: Path) -> None:
    original = make_executor_trajectory(GRASP_BY_ID["cautious_1"].params, success=success)
    arrays = to_core_trajectory(original)
    assert set(arrays) == {field.name for field in dataclasses.fields(executor.Trajectory)}
    assert all(isinstance(a, np.ndarray) and not a.dtype.hasobject for a in arrays.values())
    assert arrays["phase"].tolist() == ["descend", "close", "lift", "lift"]
    for name in ("params", "final_phase", "end_reason"):
        assert arrays[name].shape == () and arrays[name].dtype.kind == "U", name
    assert json.loads(arrays["params"].item()) == dataclasses.asdict(original.params)
    np.savez_compressed(tmp_path / "t.npz", **arrays)
    assert_same_trajectory(executor.load_trajectory(tmp_path / "t.npz"), original)


def test_metadata_mapping(setup: LiftSetup) -> None:
    calibration = calibration_schedule(SEED, GRASPS)[7]
    metadata = make_eval_metadata(calibration, PhysicsRegime(0.5, 0.7), FAKE_CUBE)
    assert (metadata.episode_id, metadata.phase) == ("seed-1060/calibration/007", "calibration")
    assert metadata.block_index == 0
    assert metadata.hidden_regime == calibration.finish
    assert (metadata.hidden_friction, metadata.hidden_mass_kg) == (0.7, 0.5)
    # Half sizes 0.01, 0.02, 0.04: 2 * (8e-6) ** (1/3) = 0.04. The arithmetic mean gives 0.0467.
    assert metadata.hidden_cube_size_m == pytest.approx(0.04, abs=1e-12)

    online = online_schedule(SEED, 2)[7]  # the last block is glossy
    metadata = make_eval_metadata(online, setup.glossy, FAKE_CUBE)
    assert (metadata.episode_id, metadata.phase) == ("seed-1060/online/007", "online")
    assert (metadata.block_index, metadata.hidden_regime) == (4, "glossy")


def test_run_config(setup: LiftSetup) -> None:
    config = run_config("graph", setup)
    assert (config.run_id, config.variant, config.seed) == (
        "m5-test/graph/seed-1060",
        "graph",
        SEED,
    )
    assert (config.experiment_id, config.bandwidth) == ("m5-test", BANDWIDTH)
    assert config.pose_sequence_id == "lift-poses-1/seed-1060"
    assert config.regime_schedule_id == "lift-mgmg-1/calibration-64/block-2/regimes-f2b2378a"
    assert config.candidate_set_version == "lift-grasp-1"
    assert config.feature_schema == LIFT_FEATURE_SCHEMA
    assert dict(config.software_versions) == {"robosuite": "1.5.2", "mujoco": "3.3.0"}
    default = make_run_config("base", SEED, setup, experiment_id="e", bandwidth=None)
    assert default.regime_schedule_id == "lift-mgmg-1/calibration-64/block-20/regimes-f2b2378a"
    bare = run_config("flat", setup, calibrated=False)
    assert bare.regime_schedule_id == "lift-mgmg-1/calibration-0/block-2/regimes-f2b2378a"
    unchosen: Any = make_run_config
    with pytest.raises(TypeError):
        unchosen("graph", SEED, setup, experiment_id="e")
    with pytest.raises(ValidationError):
        make_run_config("graph", SEED, setup, experiment_id="e", bandwidth=None)


# --- Calibration through the seams ---------------------------------------------------------------


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLift:
    return FakeLift(monkeypatch)


@pytest.fixture
def calibration(fake: FakeLift, setup: LiftSetup) -> Calibration:
    attempts = simulate_calibration(SEED, setup)
    fake.clear()
    return attempts


def test_simulated_calibration_follows_the_plan_and_opens_no_database(
    fake: FakeLift, setup: LiftSetup, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("simulate_calibration opened a memory")

    monkeypatch.setattr(EpisodicMemory, "open", refuse)
    fake.labeler = every_label
    attempts = simulate_calibration(SEED, setup)

    assert fake.names == ["make_env", *["reset", "context", "execute", "label"] * 64]
    assert fake.details("make_env") == [SEED]
    assert [env.closed for env in fake.envs] == [1]
    assert tuple(attempt.scheduled for attempt in attempts) == calibration_schedule(SEED, GRASPS)
    plan = expected_plan(SEED)
    labels = [str(attempt.result.label) for attempt in attempts]
    assert set(labels) == {label.value for label in OutcomeLabel}
    for index, (attempt, (finish, _, candidate_id)) in enumerate(zip(attempts, plan, strict=True)):
        assert attempt.candidate_id == candidate_id
        assert attempt.trajectory.params == GRASP_BY_ID[candidate_id].params
        assert attempt.context.categorical["finish"] == finish
        assert attempt.context.recent_outcomes == tuple(labels[max(0, index - 5) : index])
        regime = PhysicsRegime(1.2, 0.3) if finish == "glossy" else PhysicsRegime(0.09, 1.0)
        assert attempt.eval_metadata == make_eval_metadata(attempt.scheduled, regime, FAKE_CUBE)
    assert [regime for regime, _ in fake.details("reset")] == [
        setup.regime(finish, FAKE_CUBE) for finish, _, _ in plan
    ]
    assert [pose for _, pose in fake.details("reset")] == expected_poses(SEED, 10, 64)


@pytest.mark.parametrize("event", ["reset", "context", "execute", "label"])
def test_simulated_calibration_closes_the_environment_on_error(
    event: str, fake: FakeLift, setup: LiftSetup
) -> None:
    fake.fail_at = (event, 3)
    with pytest.raises(RuntimeError) as caught:
        simulate_calibration(SEED, setup)
    assert caught.value is fake.error
    assert [env.closed for env in fake.envs] == [1]


def test_replay_ranks_and_records_each_attempt_as_of_the_earlier_ones(
    fake: FakeLift, calibration: Calibration, setup: LiftSetup, tmp_path: Path
) -> None:
    path = tmp_path / "run.sqlite"
    config = run_config("graph", setup)
    replay_calibration(EpisodicMemory.open(path, config), calibration, GRASPS)
    assert fake.names == ["rerank", "record"] * 64  # no simulator call
    for index, call in enumerate(fake.details("rerank")):
        assert call["context"] == calibration[index].context
        assert tuple(call["candidates"]) == CORE
        assert call["ranked"].as_of_decision_id == index  # IDs start at 1
    table = decisions(path)
    assert [row["candidate_id"] for row in table] == [a.candidate_id for a in calibration]
    assert {row["selector_source"] for row in table} == {"calibration"}
    assert check_store(path, config) == ()


# --- record_attempt ------------------------------------------------------------------------------


@pytest.mark.parametrize("metadata", [None, {}, "seed-1060/calibration/000"])
def test_nothing_is_recorded_without_metadata(
    metadata: Any, fake: FakeLift, calibration: Calibration, setup: LiftSetup, tmp_path: Path
) -> None:
    path = tmp_path / "run.sqlite"
    memory = EpisodicMemory.open(path, run_config("flat", setup))
    first, second = calibration[:2]
    ranked = memory.rerank(first.context, CORE)
    assert record_attempt(memory, ranked, first, selector_source=SelectorSource.CALIBRATION) == 1

    ranked = memory.rerank(second.context, CORE)
    tables, files = table_contents(path), file_hashes(tmp_path)
    calls = fake.count("record")
    bare = dataclasses.replace(second, eval_metadata=metadata)
    with pytest.raises(ValidationError):
        record_attempt(memory, ranked, bare, selector_source=SelectorSource.CALIBRATION)
    assert fake.count("record") == calls  # refused by the adapter, not by the memory
    assert (table_contents(path), file_hashes(tmp_path)) == (tables, files)
    # The refusal used nothing up: the same ranking records once the metadata is there.
    assert record_attempt(memory, ranked, second, selector_source=SelectorSource.CALIBRATION) == 2


def test_record_attempt_stores_the_executed_candidate(
    calibration: Calibration, setup: LiftSetup, tmp_path: Path
) -> None:
    path = tmp_path / "run.sqlite"
    memory = EpisodicMemory.open(path, run_config("base", setup))
    executed = next(a for a in calibration if a.candidate_id == "yaw_2")
    ranked = memory.rerank(executed.context, CORE)
    assert ranked.selected_candidate_id == "standard_0"
    with pytest.raises(SelectionError):  # another grasp than the selected one needs a source
        record_attempt(memory, ranked, executed, selector_source=None)
    assert decisions(path) == []
    record_attempt(memory, ranked, executed, selector_source=SelectorSource.CALIBRATION)
    (row,) = decisions(path)
    metadata = executed.eval_metadata
    assert (row["candidate_id"], row["selector_source"]) == ("yaw_2", "calibration")
    assert (row["outcome"], row["return_value"]) == (
        str(executed.result.label),
        executed.result.return_value,
    )
    for name in ("episode_id", "block_index", "phase", "hidden_regime", "hidden_friction"):
        assert row[name] == getattr(metadata, name)
    assert row["hidden_mass_kg"] == metadata.hidden_mass_kg
    assert row["hidden_cube_size_m"] == metadata.hidden_cube_size_m


# --- Refusals ------------------------------------------------------------------------------------


class Request(NamedTuple):
    config: MemoryConfig
    setup: LiftSetup
    calibration: Sequence[ExecutedAttempt]
    attempts_per_block: int = PER_BLOCK


def edit(request: Request, index: int, **changes: Any) -> Request:
    attempts = list(request.calibration)
    attempts[index] = dataclasses.replace(attempts[index], **changes)
    return request._replace(calibration=tuple(attempts))


def other_variant(request: Request) -> Request:
    """Same family, so the coverage stays full, but not the planned grasp."""
    grasp = GRASP_BY_ID[request.calibration[0].candidate_id]
    return edit(request, 0, candidate_id=f"{grasp.family}_{(grasp.variant + 1) % 3}")


def other_pose(request: Request) -> Request:
    scheduled = request.calibration[9].scheduled
    pose = dataclasses.replace(scheduled.pose, x_m=scheduled.pose.x_m / 2)
    return edit(request, 9, scheduled=dataclasses.replace(scheduled, pose=pose))


def swapped(request: Request) -> Request:
    first, second, *rest = request.calibration
    return request._replace(calibration=(second, first, *rest))


def other_history(request: Request) -> Request:
    context = dataclasses.replace(request.calibration[9].context, recent_outcomes=("success",))
    return edit(request, 9, context=context)


def other_label(request: Request) -> Request:
    """The next contexts then remember another outcome than the one recorded."""
    return edit(request, 9, result=make_result(OutcomeLabel.TIMEOUT))


def other_family(request: Request) -> Request:
    family = GRASP_BY_ID[request.calibration[0].candidate_id].family
    return edit(request, 0, candidate_id="yaw_0" if family != "yaw" else "offset_0")


def other_finish(request: Request) -> Request:
    """A context that shows the agent another finish than the scheduled one."""
    context = request.calibration[9].context
    flipped = {"matte": "glossy", "glossy": "matte"}[context.categorical["finish"]]
    return edit(request, 9, context=dataclasses.replace(context, categorical={"finish": flipped}))


def other_params(request: Request) -> Request:
    """A trajectory of another grasp of the same family than the recorded one."""
    attempt = request.calibration[9]
    grasp = GRASP_BY_ID[attempt.candidate_id]
    executed = GRASP_BY_ID[f"{grasp.family}_{(grasp.variant + 1) % 3}"].params
    return edit(request, 9, trajectory=dataclasses.replace(attempt.trajectory, params=executed))


def other_physics(**changes: float) -> Callable[[Request], Request]:
    """One glossy attempt whose metadata comes from a setup with other hidden values."""

    def change(request: Request) -> Request:
        index = max(i for i, a in enumerate(request.calibration) if a.scheduled.finish == "glossy")
        metadata = dataclasses.replace(request.calibration[index].eval_metadata, **changes)
        return edit(request, index, eval_metadata=metadata)

    return change


def no_metadata(request: Request) -> Request:
    """On matte, where no comparison with the setup would notice it."""
    finishes = [attempt.scheduled.finish for attempt in request.calibration]
    return edit(request, finishes.index("matte"), eval_metadata=None)


CALIBRATION_REFUSALS: list[tuple[Callable[[Request], Request], type[Exception]]] = [
    (lambda r: r._replace(calibration=()), CalibrationCoverageError),
    (lambda r: r._replace(calibration=r.calibration[:-1]), CalibrationCoverageError),
    (lambda r: r._replace(calibration=r.calibration[1:]), CalibrationCoverageError),
    (other_family, CalibrationCoverageError),
    (lambda r: r._replace(calibration=(*r.calibration, r.calibration[-1])), ValidationError),
    (other_variant, ValidationError),
    (other_pose, ValidationError),
    (swapped, ValidationError),
    (other_history, ValidationError),
    (other_label, ValidationError),
    (other_finish, ValidationError),
    (other_params, ValidationError),
]
# Only `run_condition` knows the setup, so `replay_calibration` cannot check these.
SETUP_REFUSALS: list[tuple[Callable[[Request], Request], type[Exception]]] = [
    (other_physics(hidden_friction=0.4375), ValidationError),
    (other_physics(hidden_mass_kg=2.625), ValidationError),
    (no_metadata, ValidationError),
]
CONFIG_REFUSALS: list[tuple[Callable[[Request], Request], type[Exception]]] = [
    (
        lambda r: r._replace(config=dataclasses.replace(r.config, seed=OTHER_SEED)),
        ConfigMismatchError,
    ),
    (
        lambda r: r._replace(config=dataclasses.replace(r.config, pose_sequence_id="other")),
        ConfigMismatchError,
    ),
    (
        lambda r: r._replace(config=dataclasses.replace(r.config, regime_schedule_id="other")),
        ConfigMismatchError,
    ),
    (
        lambda r: r._replace(setup=dataclasses.replace(r.setup, sha256="0" * 64)),
        ConfigMismatchError,
    ),
    (lambda r: r._replace(attempts_per_block=PER_BLOCK + 1), ConfigMismatchError),
    (  # calibration given to a run that is declared uncalibrated
        lambda r: r._replace(config=run_config("graph", r.setup, calibrated=False)),
        ValidationError,
    ),
    (  # calibration of another seed
        lambda r: r._replace(config=run_config("graph", r.setup, seed=OTHER_SEED)),
        ValidationError,
    ),
]


@pytest.mark.parametrize(
    ("change", "error"), CONFIG_REFUSALS + CALIBRATION_REFUSALS + SETUP_REFUSALS
)
def test_run_condition_refuses_before_creating_a_file(
    change: Callable[[Request], Request],
    error: type[Exception],
    fake: FakeLift,
    calibration: Calibration,
    setup: LiftSetup,
    tmp_path: Path,
) -> None:
    request = change(Request(run_config("graph", setup), setup, calibration))
    with pytest.raises(error):
        run_condition(
            tmp_path / "run.sqlite",
            request.config,
            request.setup,
            request.calibration,
            attempts_per_block=request.attempts_per_block,
        )
    assert list(tmp_path.iterdir()) == []
    assert fake.events == []


@pytest.mark.parametrize(("change", "error"), CALIBRATION_REFUSALS)
def test_replay_refuses_before_the_first_write(
    change: Callable[[Request], Request],
    error: type[Exception],
    fake: FakeLift,
    calibration: Calibration,
    setup: LiftSetup,
    tmp_path: Path,
) -> None:
    request = change(Request(run_config("graph", setup), setup, calibration))
    path = tmp_path / "run.sqlite"
    memory = EpisodicMemory.open(path, request.config)
    with pytest.raises(error):
        replay_calibration(memory, request.calibration, GRASPS)
    assert decisions(path) == [] and fake.events == []


def test_an_existing_file_is_never_resumed_or_changed(
    fake: FakeLift, calibration: Calibration, setup: LiftSetup, tmp_path: Path
) -> None:
    path = tmp_path / "run.sqlite"
    config = run_config("graph", setup)
    fake.fail_at = ("execute", 3)
    with pytest.raises(RuntimeError):
        run_condition(path, config, setup, calibration, attempts_per_block=PER_BLOCK)
    fake.fail_at = None
    before = file_hashes(tmp_path)
    assert before
    with pytest.raises(FileExistsError):
        run_condition(path, config, setup, calibration, attempts_per_block=PER_BLOCK)
    assert file_hashes(tmp_path) == before


@pytest.mark.parametrize("names", [(), ("00000001.npz", "note.txt")])
def test_a_left_over_trajectory_directory_is_refused(
    names: tuple[str, ...],
    fake: FakeLift,
    calibration: Calibration,
    setup: LiftSetup,
    tmp_path: Path,
) -> None:
    """Its files would be overwritten, or reported as orphans of the new run."""
    left_over = tmp_path / "run.sqlite_trajectories"
    left_over.mkdir()
    for name in names:
        (left_over / name).write_bytes(b"earlier run")
    before = file_hashes(tmp_path)
    config = run_config("graph", setup)
    with pytest.raises(FileExistsError):
        run_condition(
            tmp_path / "run.sqlite", config, setup, calibration, attempts_per_block=PER_BLOCK
        )
    assert list(tmp_path.iterdir()) == [left_over]  # no database
    assert file_hashes(tmp_path) == before and len(before) == len(names)
    assert fake.events == []


# --- The attempt loop through the seams ----------------------------------------------------------


def fake_run(
    variant: str, setup: LiftSetup, calibration: Calibration, directory: Path
) -> tuple[Path, MemoryConfig]:
    directory.mkdir(exist_ok=True)
    path, config = directory / f"{variant}.sqlite", run_config(variant, setup)
    run_condition(path, config, setup, calibration, attempts_per_block=PER_BLOCK)
    return path, config


@pytest.mark.parametrize("variant", VARIANTS)
def test_loop_order_history_and_selection(
    variant: str, fake: FakeLift, calibration: Calibration, setup: LiftSetup, tmp_path: Path
) -> None:
    path, config = fake_run(variant, setup, calibration, tmp_path)

    assert fake.names == ["rerank", "record"] * 64 + ["make_env"] + ATTEMPT * 8
    assert fake.details("make_env") == [SEED]
    assert [env.closed for env in fake.envs] == [1]

    finishes = ["matte", "matte", "glossy", "glossy"] * 2
    table = decisions(path)
    online = table[64:]
    labels = [row["outcome"] for row in table]
    reranks = fake.details("rerank")[64:]
    regimes, poses = zip(*fake.details("reset"), strict=True)
    assert list(poses) == expected_poses(SEED, 12, 8)
    assert list(regimes) == [setup.regime(finish, FAKE_CUBE) for finish in finishes]
    for index, finish in enumerate(finishes):
        earlier = tuple(labels[: 64 + index])  # without the current label
        seen_finish, seen_labels = fake.details("context")[index]
        assert seen_finish == finish
        assert seen_labels[-5:] == earlier[-5:]
        context, ranked = reranks[index]["context"], reranks[index]["ranked"]
        assert context.recent_outcomes == earlier[-5:]
        assert set(context.numeric) == NUMERIC_FIELDS
        assert dict(context.categorical) == {"finish": finish}
        assert tuple(reranks[index]["candidates"]) == CORE
        assert ranked.as_of_decision_id == 64 + index

        row = online[index]
        if variant == "finish_rule":
            wanted = ("standard_0" if finish == "matte" else "cautious_0", "rule")
        elif variant == "base":
            wanted = ("standard_0", "base")
        else:
            wanted = (ranked.selected_candidate_id, "memory" if ranked.override else "base")
        assert (row["candidate_id"], row["selector_source"]) == wanted
        assert fake.details("execute")[index] == GRASP_BY_ID[wanted[0]].params
        assert (row["block_index"], row["phase"]) == (index // 2 + 1, "online")
        assert row["episode_id"] == f"seed-1060/online/{index:03d}"
    if variant in MEMORY_VARIANTS:
        # In this synthetic world only the slow lift holds on glossy. Without an override here,
        # the memory rows above would check nothing.
        assert "memory" in {row["selector_source"] for row in online}
    assert_history_is_the_previous_five_labels(table)
    assert check_store(path, config) == ()


def test_the_finish_rule_reads_the_context_not_the_schedule(
    fake: FakeLift, calibration: Calibration, setup: LiftSetup, tmp_path: Path
) -> None:
    build = fake.build

    def flipped(observed: Any, finish: str, earlier: Any) -> Any:
        return build(observed, "matte" if finish == "glossy" else "glossy", earlier)

    fake.build = flipped
    path, _ = fake_run("finish_rule", setup, calibration, tmp_path)
    executed = [row["candidate_id"] for row in decisions(path)[64:]]
    assert executed == ["cautious_0", "cautious_0", "standard_0", "standard_0"] * 2


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_hidden_physics_reaches_only_the_metadata(
    variant: str,
    fake: FakeLift,
    calibration: Calibration,
    setup: LiftSetup,
    tmp_path: Path,
) -> None:
    """Other hidden values with the same outcomes change nothing but the hidden columns."""
    path, _ = fake_run(variant, setup, calibration, tmp_path / "a")
    altered = dataclasses.replace(setup, glossy=PhysicsRegime(2.625, 0.4375))
    fake.clear()
    other = simulate_calibration(SEED, altered)
    altered_path, _ = fake_run(variant, altered, other, tmp_path / "b")

    first, second = decisions(path), decisions(altered_path)
    hidden = ("hidden_friction", "hidden_mass_kg")
    assert without_clock(first, *hidden) == without_clock(second, *hidden)
    assert without_clock(audits(path)) == without_clock(audits(altered_path))
    glossy = [row for row in second if row["finish"] == "glossy"]
    assert {(row["hidden_mass_kg"], row["hidden_friction"]) for row in glossy} == {(2.625, 0.4375)}


def test_every_label_is_stored_with_a_matching_failure_type(
    fake: FakeLift, setup: LiftSetup, tmp_path: Path
) -> None:
    fake.labeler = every_label
    calibration = simulate_calibration(SEED, setup)
    path, config = fake_run("graph", setup, calibration, tmp_path)
    table = decisions(path)
    assert {row["outcome"] for row in table} == {label.value for label in OutcomeLabel}
    for row in table:
        success = row["outcome"] == "success"
        assert row["failure_type"] == (None if success else row["outcome"])
    pairs = rows(
        path,
        "SELECT DISTINCT o.target_node_id AS outcome, f.target_node_id AS failure "
        "FROM graph_edges o JOIN graph_edges f USING (decision_id) "
        "WHERE o.relation = 'HAD_OUTCOME' AND f.relation = 'FAILED_WITH'",
    )
    assert len(pairs) == len(FAILURES) == 5
    for pair in pairs:
        assert pair["outcome"].split(":")[1] == pair["failure"].split(":")[1]
    assert_history_is_the_previous_five_labels(table)
    assert check_store(path, config) == ()


@pytest.mark.parametrize("event", ["reset", "context", "rerank", "execute", "label", "record"])
def test_an_error_leaves_no_record_and_closes_the_environment(
    event: str, fake: FakeLift, calibration: Calibration, setup: LiftSetup, tmp_path: Path
) -> None:
    path, config = tmp_path / "run.sqlite", run_config("graph", setup)
    before_online = 64 if event in ("rerank", "record") else 0
    fake.fail_at = (event, before_online + 3)  # the fourth online attempt
    with pytest.raises(RuntimeError) as caught:
        run_condition(path, config, setup, calibration, attempts_per_block=PER_BLOCK)
    assert caught.value is fake.error
    assert len(decisions(path)) == len(audits(path)) == 64 + 3
    assert [env.closed for env in fake.envs] == [1]
    assert check_store(path, config) == ()  # no orphan trajectory either


def test_run_lengths_with_and_without_calibration(
    fake: FakeLift, calibration: Calibration, setup: LiftSetup, tmp_path: Path
) -> None:
    config = run_config("base", setup, attempts_per_block=20)
    run_condition(tmp_path / "full.sqlite", config, setup, calibration)
    phases = Counter(row["phase"] for row in decisions(tmp_path / "full.sqlite"))
    assert phases == {"calibration": 64, "online": 80}

    fake.clear()
    bare = run_config("graph", setup, attempts_per_block=20, calibrated=False)
    run_condition(tmp_path / "bare.sqlite", bare, setup, ())
    table = decisions(tmp_path / "bare.sqlite")
    assert Counter(row["phase"] for row in table) == {"online": 80}
    assert json.loads(table[0]["context_json"])["recent_outcomes"] == []
    assert_history_is_the_previous_five_labels(table)
    # The poses stay paired with the calibrated runs.
    assert [pose for _, pose in fake.details("reset")] == expected_poses(SEED, 12, 80)


# --- Simulation ----------------------------------------------------------------------------------


class Run(NamedTuple):
    path: Path
    config: MemoryConfig


def simulate(variants: Sequence[str], setup: LiftSetup, directory: Path) -> dict[str, Run]:
    calibration = simulate_calibration(SEED, setup)
    runs = {}
    for variant in variants:
        # The file name is stored in trajectory paths, so repeats use the same one.
        runs[variant] = Run(directory / f"{variant}.sqlite", run_config(variant, setup))
        run_condition(*runs[variant], setup, calibration, attempts_per_block=PER_BLOCK)
    return runs


@pytest.fixture(scope="module")
def simulated(setup: LiftSetup, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Run]:
    return simulate(VARIANTS, setup, tmp_path_factory.mktemp("simulated"))


@pytest.fixture(scope="module")
def repeated(setup: LiftSetup, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Run]:
    return simulate(MEMORY_VARIANTS, setup, tmp_path_factory.mktemp("repeated"))


# (index in the online schedule, candidate). Indices 0 and 1 are matte, 2 and 3 glossy, and each
# has its own pose. Both warm-ups differ from their target in pose, and in finish or candidate.
INDEPENDENCE_CASES = {
    "matte standard": ((0, "standard_0"), ((3, "standard_0"), (1, "cautious_0"))),
    "glossy standard": ((2, "standard_0"), ((1, "cautious_0"), (3, "cautious_0"))),
    "glossy cautious": ((2, "cautious_0"), ((3, "standard_0"), (1, "standard_0"))),
}


@pytest.mark.parametrize("case", INDEPENDENCE_CASES)
def test_an_attempt_does_not_depend_on_earlier_attempts(case: str, setup: LiftSetup) -> None:
    """Pairing across variants relies on this: they run different grasps in one environment."""
    schedule = online_schedule(SEED, PER_BLOCK)
    target, warm_ups = INDEPENDENCE_CASES[case]
    assert schedule[target[0]].finish == case.split()[0]
    assert {index: schedule[index].finish for index, _ in warm_ups} == {1: "matte", 3: "glossy"}

    def last_of(*items: tuple[int, str]) -> executor.Trajectory:
        """Run the attempts in one new environment and return the last trajectory."""
        env = make_lift_env(SEED)
        try:
            for index, candidate_id in items:
                pose, finish = schedule[index].pose, schedule[index].finish
                regime = setup.glossy if finish == "glossy" else matte_regime(env.hidden_cube)
                observed = reset_attempt(env, regime, CubePose(pose.x_m, pose.y_m, pose.yaw_rad))
                params = GRASP_BY_ID[candidate_id].params
                trajectory = executor.execute(env, observed, params)
            return trajectory
        finally:
            env.close()

    assert_same_trajectory(last_of(target), last_of(*warm_ups, target))


@pytest.mark.parametrize("variant", VARIANTS)
def test_simulated_run_is_complete_and_consistent(
    variant: str, simulated: dict[str, Run], setup: LiftSetup
) -> None:
    path, config = simulated[variant]
    assert check_store(path, config) == ()
    table = decisions(path)
    calibration, online = table[:64], table[64:]
    assert len(table) == 72 and len(audits(path)) == 72
    assert Counter((row["finish"], row["candidate_family"]) for row in calibration) == {
        (finish, family): 8 for finish in ("matte", "glossy") for family in FAMILIES
    }
    assert [row["candidate_id"] for row in calibration] == [c for *_, c in expected_plan(SEED)]
    assert {row["phase"] for row in calibration} == {"calibration"}
    assert [row["finish"] for row in online] == ["matte", "matte", "glossy", "glossy"] * 2
    assert [row["block_index"] for row in online] == [1, 1, 2, 2, 3, 3, 4, 4]
    assert_history_is_the_previous_five_labels(table)

    poses = expected_poses(SEED, 10, 64) + expected_poses(SEED, 12, 8)
    env = make_lift_env(SEED)
    cube = env.hidden_cube
    env.close()
    size = 2 * math.prod(cube.half_size_m) ** (1 / 3)
    regimes = {"matte": (1.0, cube.default_mass_kg), "glossy": (0.3, 1.2)}
    for index, (row, (x, y, yaw)) in enumerate(zip(table, poses, strict=True)):
        numeric = json.loads(row["context_json"])["numeric"]
        assert set(numeric) == NUMERIC_FIELDS
        assert (numeric["cube_x_m"], numeric["cube_y_m"]) == pytest.approx((x, y), abs=1e-9)
        assert numeric["cube_yaw_sin"] == pytest.approx(math.sin(yaw), abs=1e-9)
        phase, number = ("calibration", index) if index < 64 else ("online", index - 64)
        assert row["episode_id"] == f"seed-1060/{phase}/{number:03d}"
        assert row["phase"] == phase
        assert row["hidden_regime"] == row["finish"]
        assert (row["hidden_friction"], row["hidden_mass_kg"]) == regimes[row["finish"]]
        assert row["hidden_cube_size_m"] == pytest.approx(size, rel=1e-12)
        assert row["failure_type"] == (None if row["outcome"] == "success" else row["outcome"])
        trajectory = executor.load_trajectory(path.parent / row["trajectory_path"])
        assert trajectory.params == GRASP_BY_ID[row["candidate_id"]].params
        assert row["max_cube_height_m"] == trajectory.cube_height_m.max()


@pytest.mark.parametrize("variant", VARIANTS)
def test_simulated_selection_follows_the_variant(variant: str, simulated: dict[str, Run]) -> None:
    path, _ = simulated[variant]
    table = decisions(path)
    assert {row["selector_source"] for row in table[:64]} == {"calibration"}
    for row, audit in zip(table[64:], audits(path)[64:], strict=True):
        critic = json.loads(audit["candidate_scores_json"])["critic"]
        if variant == "finish_rule":
            grasp = "standard_0" if row["finish"] == "matte" else "cautious_0"
            wanted = (grasp, "rule", 0)
        elif variant == "base":
            wanted = ("standard_0", "base", 0)
        else:
            override = critic["override"]
            source = "memory" if override else "base"
            wanted = (critic["selected_candidate_id"], source, int(override))
        assert (row["candidate_id"], row["selector_source"], row["override"]) == wanted
        assert audit["selected_candidate_id"] == row["candidate_id"]


def test_variants_share_calibration_and_online_conditions(simulated: dict[str, Run]) -> None:
    reference = simulated["base"].path
    expected = decisions(reference)
    shared = ("episode_id", "finish", "block_index", "phase", "seed", "pose_sequence_id")
    shared += ("regime_schedule_id", "hidden_regime", "hidden_friction", "hidden_mass_kg")
    shared += ("hidden_cube_size_m",)
    calibrated = ("context_json", "candidate_id", "candidate_params_json", "vector_blob")
    calibrated += ("outcome", "failure_type", "return_value", "max_cube_height_m")
    calibrated += ("grasp_established", "hold_steps")
    for variant in VARIANTS[1:]:
        path = simulated[variant].path
        for index, (row, other) in enumerate(zip(decisions(path), expected, strict=True)):
            for column in shared + (calibrated if index < 64 else ()):
                assert row[column] == other[column], (variant, index, column)
            if index < 64:
                assert_same_arrays(stored_arrays(path, row), stored_arrays(reference, other))
            else:
                first, second = (json.loads(r["context_json"]) for r in (row, other))
                assert first["numeric"] == second["numeric"]


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_repeating_a_seed_reproduces_every_decision(
    variant: str, simulated: dict[str, Run], repeated: dict[str, Run]
) -> None:
    first, second = simulated[variant], repeated[variant]
    assert first.config == second.config
    assert without_clock(decisions(first.path)) == without_clock(decisions(second.path))
    assert without_clock(audits(first.path)) == without_clock(audits(second.path))
    pairs = zip(decisions(first.path), decisions(second.path), strict=True)
    for row, other in pairs:
        assert_same_arrays(stored_arrays(first.path, row), stored_arrays(second.path, other))


def summary(run: Run) -> dict[str, Any]:
    table = decisions(run.path)

    def counts(part: list[dict[str, Any]], *columns: str) -> dict[str, int]:
        found = Counter("/".join(row[column] for column in columns) for row in part)
        return dict(sorted(found.items()))

    calibration = [row for row in table if row["phase"] == "calibration"]
    online = [row for row in table if row["phase"] == "online"]
    return {
        "decisions": len(table),
        "check_store_issues": [str(issue) for issue in check_store(*run)],
        "coverage": counts(calibration, "finish", "candidate_family"),
        "calibration_labels": counts(calibration, "finish", "candidate_family", "outcome"),
        "sources": counts(table, "selector_source"),
        "online_overrides": sum(row["override"] for row in online),
        "online_labels": counts(online, "finish", "outcome"),
        "online_candidates": [
            [row["finish"], row["candidate_id"], row["selector_source"], row["outcome"]]
            for row in online
        ],
    }


def copy_run(source: Path, target: Path) -> None:
    """Copy a database and its trajectories over an earlier copy, without deleting anything.

    Fails before writing if the target directory holds a file that this run does not replace.
    """
    trajectories = source.parent / f"{source.name}_trajectories"
    names = [source.name, *(f"{trajectories.name}/{file.name}" for file in trajectories.iterdir())]
    unexpected = set(file_hashes(target)) - set(names)
    assert not unexpected, f"remove these left-over files by hand: {sorted(unexpected)}"
    (target / trajectories.name).mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(source.parent / name, target / name)
    copied = {
        name: hashlib.sha256((source.parent / name).read_bytes()).hexdigest() for name in names
    }
    assert file_hashes(target) == copied


def test_the_evidence_copy_replaces_old_files_and_refuses_unknown_ones(
    fake: FakeLift, calibration: Calibration, setup: LiftSetup, tmp_path: Path
) -> None:
    path, config = fake_run("graph", setup, calibration, tmp_path / "source")
    target = tmp_path / "copy"
    copy_run(path, target)
    stale = target / "graph.sqlite_trajectories" / "00000001.npz"
    stale.write_bytes(b"earlier run")
    copy_run(path, target)
    assert check_store(target / path.name, config) == ()

    stale.write_bytes(b"earlier run")
    (stale.parent / "00000099.npz").write_bytes(b"a longer earlier run")
    before = file_hashes(target)
    with pytest.raises(AssertionError, match="00000099.npz"):
        copy_run(path, target)
    assert file_hashes(target) == before


def test_evidence_is_written(simulated: dict[str, Run]) -> None:
    sources = [*(ROOT / "src").rglob("*.py"), *(ROOT / "src").rglob("*.sql"), REGIMES]
    sources += [Path(__file__), Path(__file__).with_name("lift_helpers.py")]
    summaries = {variant: summary(run) for variant, run in simulated.items()}
    coverage = summaries["base"].pop("coverage")
    assert all(s.pop("coverage", coverage) == coverage for s in summaries.values())
    evidence = {
        "schema_version": 1,
        "command": "uv run pytest tests/test_end_to_end.py -v",
        "seed": SEED,
        "attempts_per_block": PER_BLOCK,
        "test_bandwidth": BANDWIDTH,
        "source_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(sources)
        },
        "coverage": coverage,
        "variants": summaries,
    }
    directory = ROOT / "artifacts" / "m5"
    # The copy comes first, so that a refused copy leaves the evidence file alone too.
    graph = simulated["graph"]
    copy_run(graph.path, directory / "run")
    assert check_store(directory / "run" / graph.path.name, graph.config) == ()
    (directory / "end_to_end.json").write_text(json.dumps(evidence, indent=2) + "\n")
