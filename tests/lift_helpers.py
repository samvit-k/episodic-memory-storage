"""Shared builders for the M5 tests.

The reference schedule and plan are written from the unpublished M5 specification, not from the
production scheduler. Seeds: simulate only 1060 and 1061; pure schedule tests use 1060-1069.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from episodic_memory import EpisodicMemory
from episodic_memory.adapters.lift.env import HiddenCube
from episodic_memory.adapters.lift.executor import EndReason, Phase, Trajectory
from episodic_memory.adapters.lift.outcome import AttemptOutcome, OutcomeLabel
from episodic_memory.policies.scripted_grasp import (
    GraspCandidate,
    GraspParams,
    GraspSetting,
    propose,
)

ROOT = Path(__file__).resolve().parents[1]
REGIMES = ROOT / "configs" / "regimes.toml"
SEED, OTHER_SEED = 1060, 1061
PURE_SEEDS = tuple(range(1060, 1070))
VARIANTS = ("base", "finish_rule", "vector", "flat", "graph")
MEMORY_VARIANTS = ("vector", "flat", "graph")
FAMILIES = ("standard", "offset", "yaw", "cautious")
NUMERIC_FIELDS = {
    "cube_x_m",
    "cube_y_m",
    "gripper_x_m",
    "gripper_y_m",
    "gripper_z_m",
    "rel_x_m",
    "rel_y_m",
    "cube_yaw_sin",
    "cube_yaw_cos",
    "gripper_width_m",
}
GRASPS: tuple[GraspCandidate, ...] = propose(GraspSetting("B", 0.05, 2, 0.0075, 15))
GRASP_BY_ID = {grasp.candidate_id: grasp for grasp in GRASPS}
FAILURES = tuple(label for label in OutcomeLabel if label is not OutcomeLabel.SUCCESS)

# --- Reference schedule --------------------------------------------------------------------------


def expected_poses(seed: int, tag: int, count: int) -> list[tuple[float, float, float]]:
    """x, y and yaw per attempt from one stream: +-0.03 m, +-0.03 m, +-pi/4."""
    rng = np.random.default_rng([seed, tag])
    poses = []
    for _ in range(count):
        x = float(rng.uniform(-0.03, 0.03))
        y = float(rng.uniform(-0.03, 0.03))
        poses.append((x, y, float(rng.uniform(-math.pi / 4, math.pi / 4))))
    return poses


def expected_plan(seed: int) -> list[tuple[str, str, str]]:
    """(finish, family, candidate ID), written out for three variants per family.

    Eight cells rotate over three variants: 0 1 2 0 1 2 0 1, so 3, 3 and 2 attempts.
    """
    cells = [
        (finish, family, f"{family}_{variant}")
        for finish in ("matte", "glossy")
        for family in FAMILIES
        for variant in (0, 1, 2, 0, 1, 2, 0, 1)
    ]
    return [cells[k] for k in np.random.default_rng([seed, 11]).permutation(64)]


# --- Simulation without a simulator --------------------------------------------------------------

# Half sizes with geometric mean 0.02: 0.01 * 0.02 * 0.04 = 8e-6 = 0.02 ** 3.
FAKE_CUBE = HiddenCube((0.01, 0.02, 0.04), 0.09, (1e-5, 1e-5, 1e-5))


def observation(
    x: float = 0.012, y: float = -0.02, yaw: float = 0.0, **changes: Any
) -> dict[str, Any]:
    """A Lift observation with a cube of height 0.83 seen from a gripper at (-0.1, 0.01, 1.0)."""
    values: dict[str, Any] = {
        "cube_pos": np.array([x, y, 0.83]),
        "cube_quat": np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]),
        "robot0_eef_pos": np.array([-0.1, 0.01, 1.0]),
        "robot0_gripper_qpos": np.array([0.03, -0.04]),
        "object-state": np.arange(10.0),
        "gripper_to_cube_pos": np.array([9.0, 9.0, 9.0]),
    }
    return values | changes


def make_executor_trajectory(
    params: GraspParams = GRASPS[0].params, *, success: bool = True, mark: int = 0
) -> Trajectory:
    """Four valid rows. `mark` makes the arrays of different attempts differ."""
    rows = 4
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (rows, 1))
    position = np.arange(rows * 3, dtype=np.float64).reshape(rows, 3) + mark
    return Trajectory(
        phase=(Phase.DESCEND, Phase.CLOSE, Phase.LIFT, Phase.LIFT),
        desired_pos_m=position,
        eef_pos_m=position + 0.1,
        cube_pos_m=position + 0.2,
        desired_quat=quat,
        eef_quat=-quat,
        action=np.full((rows, 7), 0.25),
        left_contact=np.array([False, True, True, success]),
        right_contact=np.array([False, True, True, True]),
        collision=np.zeros(rows, dtype=np.bool_),
        cube_height_m=np.linspace(0.02, 0.05, rows) + mark * 1e-6,
        gripper_width_m=np.linspace(0.08, 0.04, rows),
        params=params,
        final_phase=Phase.DONE if success else Phase.FAILED,
        end_reason=EndReason.COMPLETED if success else EndReason.CONTACT_LOST,
    )


def make_result(label: OutcomeLabel = OutcomeLabel.SUCCESS) -> AttemptOutcome:
    success = label is OutcomeLabel.SUCCESS
    return AttemptOutcome(
        label=label,
        grasp_established=label is not OutcomeLabel.MISSED_GRASP,
        return_value=0.98 if success else -0.12,
        max_cube_height_m=0.061 if success else 0.031,
        hold_steps=20 if success else 0,
        steps=100,
    )


class FakeEnv:
    """Only what section 5 lets the runner use: `hidden_cube` and `close()`."""

    def __init__(self) -> None:
        self.hidden_cube = FAKE_CUBE
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


Labeler = Callable[["FakeLift"], OutcomeLabel]


def slippery(fake: "FakeLift") -> OutcomeLabel:
    """Low friction makes every grasp but the slow lift slip."""
    slips = fake.regime.sliding_friction < 0.5 and fake.params.lift_speed_m > 0.01
    return OutcomeLabel.SLIP_DURING_LIFT if slips else OutcomeLabel.SUCCESS


def every_label(fake: "FakeLift") -> OutcomeLabel:
    """All six labels in a fixed order without a period of five or less."""
    return tuple(OutcomeLabel)[(fake.count("label") * 7 // 3) % 6]


class FakeLift:
    """Stands in for the runner's five seams, and logs them with `rerank` and `record`.

    `fail_at=(event, n)` raises `error` at the n-th call (0-based) of that event.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, labeler: Labeler = slippery) -> None:
        from episodic_memory.adapters.lift import runner

        self.labeler = labeler
        self.events: list[tuple[str, Any]] = []
        self.envs: list[FakeEnv] = []
        self.fail_at: tuple[str, int] | None = None
        self.error = RuntimeError("injected")
        self.regime: Any = None
        self.params: Any = None
        self.build = runner.build_context
        for name in (
            "make_lift_env",
            "reset_attempt",
            "build_context",
            "execute",
            "label_attempt",
        ):
            monkeypatch.setattr(runner, name, getattr(self, name))

        rerank, record = EpisodicMemory.rerank, EpisodicMemory.record

        def logged_rerank(memory: EpisodicMemory, context: Any, candidates: Any) -> Any:
            ranked = rerank(memory, context, candidates)
            self.log("rerank", {"context": context, "candidates": candidates, "ranked": ranked})
            return ranked

        def logged_record(memory: EpisodicMemory, *args: Any, **kwargs: Any) -> int:
            self.log("record", kwargs)
            return record(memory, *args, **kwargs)

        monkeypatch.setattr(EpisodicMemory, "rerank", logged_rerank)
        monkeypatch.setattr(EpisodicMemory, "record", logged_record)

    def log(self, event: str, detail: Any) -> None:
        if self.fail_at == (event, self.count(event)):
            raise self.error
        self.events.append((event, detail))

    def count(self, event: str) -> int:
        return sum(name == event for name, _ in self.events)

    def details(self, event: str) -> list[Any]:
        return [detail for name, detail in self.events if name == event]

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.events]

    def clear(self) -> None:
        self.events.clear()
        self.envs.clear()

    # The seams. Positional-only, because the specification says they are called positionally.

    def make_lift_env(self, seed: int, /) -> FakeEnv:
        self.log("make_env", seed)
        self.envs.append(FakeEnv())
        return self.envs[-1]

    def reset_attempt(self, env: FakeEnv, regime: Any, pose: Any, /) -> dict[str, Any]:
        assert env is self.envs[-1] and not env.closed
        self.regime = regime
        self.log("reset", (regime, (pose.x, pose.y, pose.yaw)))
        self.observed = observation(pose.x, pose.y, pose.yaw)
        return self.observed

    def build_context(
        self, observed: Mapping[str, Any], finish: str, earlier: Sequence[str], /
    ) -> Any:
        assert observed is self.observed
        self.log("context", (finish, tuple(earlier)))
        return self.build(observed, finish, earlier)

    def execute(self, env: FakeEnv, observed: Mapping[str, Any], params: Any, /) -> Trajectory:
        assert env is self.envs[-1] and observed is self.observed
        self.params = params
        self.log("execute", params)
        self.label = self.labeler(self)
        return make_executor_trajectory(
            params, success=self.label is OutcomeLabel.SUCCESS, mark=self.count("execute")
        )

    def label_attempt(self, trajectory: Trajectory, /) -> AttemptOutcome:
        self.log("label", self.label)
        return make_result(self.label)
