"""Runs Lift attempts against an episodic memory: calibration, replay and the online loop."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from importlib import metadata
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from episodic_memory import (
    ConfigMismatchError,
    Context,
    EpisodicMemory,
    EvalMetadata,
    MemoryConfig,
    Outcome,
    RankedCandidates,
    SelectorSource,
    ValidationError,
)
from episodic_memory.adapters.lift import executor
from episodic_memory.adapters.lift.context import build_context
from episodic_memory.adapters.lift.env import CubePose, HiddenCube, LiftEnv, make_lift_env
from episodic_memory.adapters.lift.executor import execute
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA, to_core_candidates
from episodic_memory.adapters.lift.outcome import AttemptOutcome, OutcomeLabel, label_attempt
from episodic_memory.adapters.lift.physics import PhysicsRegime, reset_attempt
from episodic_memory.adapters.lift.regimes import LiftSetup
from episodic_memory.core.config import Variant
from episodic_memory.evaluation.scheduler import (
    ATTEMPTS_PER_BLOCK,
    ScheduledAttempt,
    calibration_schedule,
    online_schedule,
    pose_sequence_id,
    regime_schedule_id,
)
from episodic_memory.policies.calibration import coverage, require_coverage
from episodic_memory.policies.finish_rule import choose_by_finish
from episodic_memory.policies.scripted_grasp import (
    CANDIDATE_SET_VERSION,
    GraspCandidate,
    propose,
)

_Ranking = TypeVar("_Ranking", RankedCandidates, None)


@dataclass(frozen=True, slots=True)
class ExecutedAttempt:
    """One finished attempt, before it is stored in any memory."""

    scheduled: ScheduledAttempt
    context: Context
    candidate_id: str
    trajectory: executor.Trajectory
    result: AttemptOutcome
    eval_metadata: EvalMetadata


def to_core_outcome(result: AttemptOutcome) -> Outcome:
    """The outcome with the measurements that the store keeps."""
    label = str(result.label)
    return Outcome(
        label=label,
        failure_type=None if result.label is OutcomeLabel.SUCCESS else label,
        return_value=result.return_value,
        measurements={
            "max_cube_height_m": result.max_cube_height_m,
            "grasp_established": result.grasp_established,
            "hold_steps": result.hold_steps,
        },
    )


def to_core_trajectory(trajectory: executor.Trajectory) -> dict[str, NDArray[Any]]:
    """One array per field. The stored file loads with `executor.load_trajectory`."""
    arrays = {field.name: getattr(trajectory, field.name) for field in fields(trajectory)}
    return arrays | {
        "phase": np.array(trajectory.phase, dtype=np.str_),
        "params": np.array(json.dumps(asdict(trajectory.params))),
        "final_phase": np.array(str(trajectory.final_phase)),
        "end_reason": np.array(str(trajectory.end_reason)),
    }


def make_eval_metadata(
    attempt: ScheduledAttempt, regime: PhysicsRegime, cube: HiddenCube
) -> EvalMetadata:
    """Hidden evaluation labels. The episode ID is the same in every variant."""
    half_x, half_y, half_z = cube.half_size_m
    return EvalMetadata(
        episode_id=f"seed-{attempt.seed}/{attempt.phase}/{attempt.index:03d}",
        block_index=attempt.block_index,
        phase=attempt.phase,
        hidden_regime=attempt.finish,
        hidden_friction=regime.sliding_friction,
        hidden_mass_kg=regime.mass_kg,
        hidden_cube_size_m=2 * (half_x * half_y * half_z) ** (1 / 3),
    )


def record_attempt(
    memory: EpisodicMemory,
    ranked: RankedCandidates,
    executed: ExecutedAttempt,
    *,
    selector_source: SelectorSource | None,
) -> int:
    """Store an executed attempt under its ranking and return its decision ID.

    Raises:
        ValidationError: if the attempt has no evaluation metadata.
    """
    if not isinstance(executed.eval_metadata, EvalMetadata):
        raise ValidationError(
            f"a Lift attempt needs EvalMetadata, got {type(executed.eval_metadata).__name__}"
        )
    return memory.record(
        ranked,
        to_core_outcome(executed.result),
        to_core_trajectory(executed.trajectory),
        executed_candidate_id=executed.candidate_id,
        selector_source=selector_source,
        eval_metadata=executed.eval_metadata,
    )


def make_run_config(
    variant: Variant,
    seed: int,
    setup: LiftSetup,
    *,
    experiment_id: str,
    bandwidth: float | None,
    calibrated: bool = True,
    attempts_per_block: int = ATTEMPTS_PER_BLOCK,
) -> MemoryConfig:
    """The config of one condition. The bandwidth is None for variants without memory.

    Raises:
        ValidationError: if a value is invalid, or the bandwidth does not fit the variant.
    """
    return MemoryConfig(
        experiment_id=experiment_id,
        run_id=f"{experiment_id}/{variant}/seed-{seed}",
        variant=variant,
        seed=seed,
        pose_sequence_id=pose_sequence_id(seed),
        regime_schedule_id=regime_schedule_id(
            calibrated=calibrated,
            attempts_per_block=attempts_per_block,
            regimes_sha256=setup.sha256,
        ),
        candidate_set_version=CANDIDATE_SET_VERSION,
        feature_schema=LIFT_FEATURE_SCHEMA,
        bandwidth=bandwidth,
        software_versions={name: metadata.version(name) for name in ("robosuite", "mujoco")},
    )


def simulate_calibration(seed: int, setup: LiftSetup) -> tuple[ExecutedAttempt, ...]:
    """Execute a seed's calibration once, for replay into the memory of every variant."""
    candidates = propose(setup.grasp)
    schedule = calibration_schedule(seed, candidates)
    history: list[str] = []
    attempts = []
    env = make_lift_env(seed)
    try:
        for scheduled in schedule:
            candidate_id = scheduled.candidate_id
            assert candidate_id is not None  # calibration_schedule sets it
            executed, _ = _run_attempt(
                env, setup, scheduled, candidates, history, _planned(candidate_id)
            )
            attempts.append(executed)
            history.append(str(executed.result.label))
    finally:
        env.close()
    return tuple(attempts)


def replay_calibration(
    memory: EpisodicMemory,
    attempts: Sequence[ExecutedAttempt],
    candidates: Sequence[GraspCandidate],
) -> None:
    """Rank and record simulated calibration attempts, each from the records before it.

    The plan fixed what was executed, so the outcomes are the same for every variant.

    Raises:
        CalibrationCoverageError: if a family has too few attempts under a finish.
        ValidationError: if the attempts are not the seed's calibration schedule in order, or
            an attempt's finish, grasp or recent outcomes contradict it.
    """
    _check_calibration(attempts, candidates)
    core_candidates = to_core_candidates(candidates)
    for executed in attempts:
        ranked = memory.rerank(executed.context, core_candidates)
        record_attempt(memory, ranked, executed, selector_source=SelectorSource.CALIBRATION)


def run_condition(
    path: Path,
    config: MemoryConfig,
    setup: LiftSetup,
    calibration: Sequence[ExecutedAttempt],
    *,
    attempts_per_block: int = ATTEMPTS_PER_BLOCK,
    open_memory: Callable[[Path, MemoryConfig], EpisodicMemory] | None = None,
) -> None:
    """Run one variant on one seed into a new database: calibration replay, then every block.

    `open_memory` replaces `EpisodicMemory.open`, and its caller closes what it opened. An error
    ends the run and leaves no record of the attempt it interrupted.

    Raises:
        FileExistsError: if the database or its trajectory directory exists. An interrupted run
            is not resumed.
        ConfigMismatchError: if the config's IDs do not describe this schedule and setup.
        CalibrationCoverageError: if a family has too few attempts under a finish.
        ValidationError: if the calibration does not belong to the config, setup or schedule.
    """
    for existing in (path, path.with_name(f"{path.name}_trajectories")):
        if existing.exists():
            raise FileExistsError(f"{existing} exists; a run needs a new database")
    candidates = propose(setup.grasp)
    _check_condition(config, setup, calibration, candidates, attempts_per_block)
    core_candidates = to_core_candidates(candidates)
    follows_rule = config.variant == "finish_rule"
    memory = (open_memory or EpisodicMemory.open)(path, config)

    def choose(context: Context) -> tuple[str, RankedCandidates]:
        ranked = memory.rerank(context, core_candidates)
        if follows_rule:
            return choose_by_finish(context.categorical["finish"], candidates), ranked
        return ranked.selected_candidate_id, ranked

    if calibration:
        replay_calibration(memory, calibration, candidates)
    history = [str(executed.result.label) for executed in calibration]
    env = make_lift_env(config.seed)
    try:
        for scheduled in online_schedule(config.seed, attempts_per_block):
            executed, ranked = _run_attempt(env, setup, scheduled, candidates, history, choose)
            record_attempt(
                memory,
                ranked,
                executed,
                selector_source=SelectorSource.RULE if follows_rule else None,
            )
            history.append(str(executed.result.label))
    finally:
        env.close()


def _planned(candidate_id: str) -> Callable[[Context], tuple[str, None]]:
    return lambda _: (candidate_id, None)


def _run_attempt(
    env: LiftEnv,
    setup: LiftSetup,
    scheduled: ScheduledAttempt,
    candidates: Sequence[GraspCandidate],
    history: Sequence[str],
    choose: Callable[[Context], tuple[str, _Ranking]],
) -> tuple[ExecutedAttempt, _Ranking]:
    """Reset, observe, choose, execute and label. `choose` sees the context and nothing hidden."""
    regime = setup.regime(scheduled.finish, env.hidden_cube)
    pose = CubePose(scheduled.pose.x_m, scheduled.pose.y_m, scheduled.pose.yaw_rad)
    observation = reset_attempt(env, regime, pose)
    context = build_context(observation, scheduled.finish, history)
    candidate_id, ranking = choose(context)
    params = next(c.params for c in candidates if c.candidate_id == candidate_id)
    trajectory = execute(env, observation, params)
    executed = ExecutedAttempt(
        scheduled=scheduled,
        context=context,
        candidate_id=candidate_id,
        trajectory=trajectory,
        result=label_attempt(trajectory),
        eval_metadata=make_eval_metadata(scheduled, regime, env.hidden_cube),
    )
    return executed, ranking


def _check_condition(
    config: MemoryConfig,
    setup: LiftSetup,
    calibration: Sequence[ExecutedAttempt],
    candidates: Sequence[GraspCandidate],
    attempts_per_block: int,
) -> None:
    calibrated_id, uncalibrated_id = (
        regime_schedule_id(
            calibrated=calibrated,
            attempts_per_block=attempts_per_block,
            regimes_sha256=setup.sha256,
        )
        for calibrated in (True, False)
    )
    if config.pose_sequence_id != pose_sequence_id(config.seed):
        raise ConfigMismatchError(
            f"pose sequence {config.pose_sequence_id!r} does not belong to seed {config.seed}"
        )
    if config.regime_schedule_id not in (calibrated_id, uncalibrated_id):
        raise ConfigMismatchError(
            f"regime schedule {config.regime_schedule_id!r} does not match this setup, "
            f"which gives {calibrated_id!r} or {uncalibrated_id!r}"
        )
    if config.regime_schedule_id == uncalibrated_id:
        if calibration:
            raise ValidationError("the config is uncalibrated, but calibration was given")
        return
    _check_calibration(calibration, candidates)
    seed = calibration[0].scheduled.seed
    if seed != config.seed:
        raise ValidationError(f"calibration is for seed {seed}, the config for {config.seed}")
    for index, attempt in enumerate(calibration):
        hidden = attempt.eval_metadata
        if not isinstance(hidden, EvalMetadata):
            raise ValidationError(f"calibration attempt {index} has no EvalMetadata")
        applied = (hidden.hidden_mass_kg, hidden.hidden_friction)
        if attempt.scheduled.finish == "glossy" and applied != (
            setup.glossy.mass_kg,
            setup.glossy.sliding_friction,
        ):
            raise ValidationError(f"calibration attempt {index} ran under another glossy regime")


def _check_calibration(
    attempts: Sequence[ExecutedAttempt], candidates: Sequence[GraspCandidate]
) -> None:
    families = {candidate.candidate_id: candidate.family for candidate in candidates}
    params = {candidate.candidate_id: candidate.params for candidate in candidates}
    unknown = {attempt.candidate_id for attempt in attempts} - set(families)
    if unknown:
        raise ValidationError(f"calibration executed unknown candidates {sorted(unknown)}")
    counts = coverage((a.scheduled.finish, families[a.candidate_id]) for a in attempts)
    require_coverage(counts, tuple(dict.fromkeys(families.values())))

    # Coverage guarantees a first attempt.
    schedule = calibration_schedule(attempts[0].scheduled.seed, candidates)
    if tuple(attempt.scheduled for attempt in attempts) != schedule:
        raise ValidationError("the attempts are not the seed's calibration schedule in order")
    labels = [str(attempt.result.label) for attempt in attempts]
    for index, attempt in enumerate(attempts):
        if attempt.candidate_id != attempt.scheduled.candidate_id:
            raise ValidationError(
                f"calibration attempt {index} executed {attempt.candidate_id!r}, "
                f"scheduled was {attempt.scheduled.candidate_id!r}"
            )
        if attempt.context.categorical.get("finish") != attempt.scheduled.finish:
            raise ValidationError(
                f"calibration attempt {index} has context {dict(attempt.context.categorical)}, "
                f"the scheduled finish was {attempt.scheduled.finish!r}"
            )
        if attempt.trajectory.params != params[attempt.candidate_id]:
            raise ValidationError(
                f"calibration attempt {index} did not execute the params of "
                f"{attempt.candidate_id!r}"
            )
        earlier = tuple(labels[:index][-LIFT_FEATURE_SCHEMA.history_length :])
        if attempt.context.recent_outcomes != earlier:
            raise ValidationError(
                f"calibration attempt {index} saw recent outcomes "
                f"{attempt.context.recent_outcomes}, the labels before it are {earlier}"
            )
