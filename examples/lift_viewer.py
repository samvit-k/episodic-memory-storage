"""Watch four attempts of the Lift demo in MuJoCo's viewer, with the reason for each choice.

The demo runs first, without a window. The viewer then repeats four of its online attempts from
the recorded grasps, and checks that each ends as recorded. One tuning seed, not evidence.

On macOS, run it with `mjpython` instead of `python`.
"""

import argparse
import json
import os
import sqlite3
import sys
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import mujoco.viewer
import numpy as np
from lift_demo import DemoSettings, load_demo, run_demo

from episodic_memory import EpisodicMemoryError, ValidationError
from episodic_memory.adapters.lift.env import (
    ACTION_DIM,
    CONTROL_FREQ_HZ,
    GRIPPER_CLOSE,
    CubePose,
    FloatArray,
    LiftEnv,
    Observation,
    make_lift_env,
)
from episodic_memory.adapters.lift.executor import Trajectory, execute, load_trajectory
from episodic_memory.adapters.lift.outcome import label_attempt
from episodic_memory.adapters.lift.physics import reset_attempt
from episodic_memory.adapters.lift.regimes import load_lift_setup
from episodic_memory.evaluation.scheduler import ScheduledAttempt, online_schedule
from episodic_memory.policies.scripted_grasp import propose

_STEP_S: Final = 1 / CONTROL_FREQ_HZ
_PAUSE_S: Final = 2.0
# Display only: the policy sees the finish as a word and never sees a colour.
_COLOURS: Final = {"matte": (0.85, 0.45, 0.2, 1.0), "glossy": (0.2, 0.5, 0.95, 1.0)}
_ONLINE_ATTEMPTS: Final = """
SELECT d.finish, d.candidate_id, d.outcome, d.trajectory_path, d.override,
       a.base_candidate_id, a.fallback_reason, a.candidate_scores_json
FROM decisions d JOIN audit_entries a USING (decision_id)
WHERE d.phase = 'online' ORDER BY d.decision_id
"""


@dataclass(frozen=True, slots=True)
class Attempt:
    """One recorded online attempt."""

    scheduled: ScheduledAttempt
    candidate_id: str
    outcome: str
    trajectory: Trajectory
    override: bool
    base_candidate_id: str
    fallback_reason: str | None
    scores: dict[str, dict[str, Any]]  # by candidate ID


class ViewerClosed(Exception):
    """The user closed the window."""


class WatchedLift(LiftEnv):
    """A Lift environment that shows every control step in real time."""

    def __init__(self, env: LiftEnv, viewer: Any) -> None:
        super().__init__(env.raw)
        self.viewer = viewer

    def step(self, action: FloatArray) -> Observation:
        started = time.monotonic()
        observation = super().step(action)
        self.show()
        time.sleep(max(0.0, _STEP_S - (time.monotonic() - started)))
        return observation

    def show(self) -> None:
        if not self.viewer.is_running():
            raise ViewerClosed
        self.viewer.sync()

    def paint_cube(self, finish: str) -> None:
        cube = self.model.geom("cube_g0_vis").id
        self.model.geom_matid[cube] = -1  # without its wood texture
        self.model.geom_rgba[cube] = _COLOURS[finish]

    def settle(self) -> None:
        """Keep the grip closed for a moment, so that a lost cube is seen to fall."""
        action = np.zeros(ACTION_DIM)
        action[-1] = GRIPPER_CLOSE
        for _ in range(round(_PAUSE_S / _STEP_S)):
            self.step(action)


def load_attempts(database: Path, settings: DemoSettings) -> list[Attempt]:
    schedule = online_schedule(settings.seed, settings.attempts_per_block)
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as store:
        store.row_factory = sqlite3.Row
        rows = store.execute(_ONLINE_ATTEMPTS).fetchall()
    return [
        Attempt(
            scheduled=scheduled,
            candidate_id=row["candidate_id"],
            outcome=row["outcome"],
            trajectory=load_trajectory(database.parent / row["trajectory_path"]),
            override=bool(row["override"]),
            base_candidate_id=row["base_candidate_id"],
            fallback_reason=row["fallback_reason"],
            scores={
                entry["candidate_id"]: entry
                for entry in json.loads(row["candidate_scores_json"])["candidates"]
            },
        )
        for scheduled, row in zip(schedule, rows, strict=True)
    ]


def choose_scenes(
    base: Sequence[Attempt], graph: Sequence[Attempt]
) -> list[tuple[str, Attempt, str]]:
    """A title, an attempt and its audit line per scene.

    Raises:
        ValidationError: if no glossy override is followed by a matte attempt.
    """
    matte = [i for i, attempt in enumerate(graph) if attempt.scheduled.finish == "matte"]
    overrides = (
        index
        for index, attempt in enumerate(graph)
        if attempt.override and attempt.scheduled.finish == "glossy" and index < matte[-1]
    )
    glossy = next(overrides, None)
    if glossy is None:
        raise ValidationError("memory made no glossy override with a matte attempt after it")
    first = matte[0]
    again = next(index for index in matte if index > glossy)
    return [
        ("Matte cube, no memory", base[first], _explain_base(base[first])),
        ("Glossy cube, no memory", base[glossy], _explain_base(base[glossy])),
        ("The same glossy cube, with memory", graph[glossy], _explain_memory(graph[glossy])),
        (
            "Matte cube again, with memory",
            graph[again],
            f"{_explain_memory(graph[again])} It took {len(graph[again].trajectory.phase)} steps, "
            f"against {len(base[again].trajectory.phase)} without memory.",
        ),
    ]


def watch(env: WatchedLift, settings: DemoSettings, attempt: Attempt) -> bool:
    """Repeat a recorded attempt in the viewer. False if it ends in another way than recorded."""
    setup = load_lift_setup(settings.regimes)
    scheduled = attempt.scheduled
    env.paint_cube(scheduled.finish)
    pose = CubePose(scheduled.pose.x_m, scheduled.pose.y_m, scheduled.pose.yaw_rad)
    observation = reset_attempt(env, setup.regime(scheduled.finish, env.hidden_cube), pose)
    env.show()
    time.sleep(_PAUSE_S)
    params = {c.candidate_id: c.params for c in propose(setup.grasp)}[attempt.candidate_id]
    trajectory = execute(env, observation, params)
    outcome, steps = str(label_attempt(trajectory).label), len(trajectory.phase)
    print(f"   Result: {outcome.replace('_', ' ')} after {steps} steps", flush=True)
    env.settle()
    recorded = attempt.outcome, len(attempt.trajectory.phase)
    if (outcome, steps) != recorded:
        print(f"   This differs from the recorded attempt: {recorded}", file=sys.stderr)
        return False
    return True


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Watch the Lift demo.")
    parser.add_argument("--config", type=Path, required=True)
    options = parser.parse_args(arguments)
    # Only the mjpython launcher sets this variable. Without it the window fails to open.
    if sys.platform == "darwin" and "MJPYTHON_BIN" not in os.environ:
        parser.error("on macOS, run this with `uv run mjpython` instead of `uv run python`")
    try:
        settings = load_demo(options.config)
        if not {"base", "graph"} <= set(settings.variants):
            raise ValidationError(f"{options.config}: variants must include base and graph")
        print("Running the demo without a window first. This takes about 40 seconds.", flush=True)
        directory = run_demo(settings)
        base, graph = (
            load_attempts(directory / f"{variant}.sqlite", settings)
            for variant in ("base", "graph")
        )
        return 0 if _show(settings, choose_scenes(base, graph)) else 1
    except ViewerClosed:
        print("\nThe window was closed, so the demo stops here.")
        return 0
    except (OSError, EpisodicMemoryError) as error:
        print(f"demo failed: {error}", file=sys.stderr)
        return 1


def _show(settings: DemoSettings, scenes: Sequence[tuple[str, Attempt, str]]) -> bool:
    raw = make_lift_env(settings.seed)
    try:
        with mujoco.viewer.launch_passive(
            raw.model, raw.data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[0] = 0  # hide the collision shapes
                viewer.cam.lookat[:] = (-0.1, 0.0, 0.95)
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.5, 145, -15
            env = WatchedLift(raw, viewer)
            print("\nOrange is matte, blue is glossy. The arm is told the finish, not the physics.")
            same = True
            for number, (title, attempt, audit) in enumerate(scenes, start=1):
                print(f"\n{number}. {title}\n   Audit: {audit}", flush=True)
                same = watch(env, settings, attempt) and same
            print("\nThis is one tuning seed, not evidence.")
            return same
    finally:
        raw.close()


def _explain_base(attempt: Attempt) -> str:
    return f"No memory. The arm uses its usual grasp, {attempt.candidate_id}."


def _explain_memory(attempt: Attempt) -> str:
    usual, chosen = attempt.base_candidate_id, attempt.candidate_id
    if attempt.fallback_reason is not None:
        reason = attempt.fallback_reason.replace("_", " ")
        return f"Memory did not have a good enough case ({reason}), so {usual} stands."
    if not attempt.override:
        return f"{_remembered(attempt, usual)} Memory keeps the usual grasp."
    return (
        f"{_remembered(attempt, usual)} {_remembered(attempt, chosen)} "
        f"Memory switches from {usual} to {chosen}."
    )


def _remembered(attempt: Attempt, candidate_id: str) -> str:
    entry = attempt.scores[candidate_id]
    return (
        f"In similar past attempts, {candidate_id} failed {entry['failure_risk']:.0%} "
        f"of the time, so it scores {entry['final_score']:.2f}."
    )


if __name__ == "__main__":
    raise SystemExit(main())
