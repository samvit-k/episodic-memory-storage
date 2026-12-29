"""Checklist 2.4: measure the effective cube contact friction during a scripted grasp.

Runs three cases with the production environment and reset path, reads `data.contact` after every
control step, and writes artifacts/m2/contact_friction.json. Exits non-zero if a phase runs out of
steps or a criterion is missed.
"""

import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any, Final

import numpy as np

from episodic_memory.adapters.lift import env as env_module
from episodic_memory.adapters.lift import physics as physics_module
from episodic_memory.adapters.lift.env import (
    ACTION_DIM,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    CubePose,
    FloatArray,
    LiftEnv,
    Observation,
    make_lift_env,
)
from episodic_memory.adapters.lift.physics import PhysicsRegime, matte_regime, reset_attempt

ARTIFACT: Final = Path(__file__).resolve().parents[2] / "artifacts/m2/contact_friction.json"
COMMAND: Final = "uv run --locked python .pipeline/measure/contact_friction.py"
SAMPLING: Final = (
    "after every control step (20 Hz) of every phase, all data.ncon contacts; "
    "pairs matched in either geom order; friction[0] and friction[1] read from data.contact"
)

M2_TEST_SEED: Final = 0
M2_TEST_GLOSSY: Final = PhysicsRegime(mass_kg=0.9, sliding_friction=0.30)
POSE: Final = CubePose(0.0, 0.0, 0.0)
TOLERANCE: Final = 1e-6

# Expected effective sliding friction: (pad-cube, table-cube).
EXPECTED: Final = {
    "matte": (1.0, 1.0),
    "glossy": (0.30, 0.30),
    "glossy_no_priority": (2.0, 1.0),
}

ACTION_SCALE_M: Final = 0.05
HOVER_M: Final = 0.10
HOVER_TOLERANCE_M: Final = 0.005
DESCEND_TOLERANCE_M: Final = 0.003
MOVE_STEPS: Final = 100
CLOSE_STEPS: Final = 15
DWELL_STEPS: Final = 10
LIFT_M: Final = 0.05
LIFT_STEPS: Final = 40


class PhaseError(RuntimeError):
    """A movement phase did not reach its target within its step limit."""


class ContactRecorder:
    """Steps the environment and records every cube contact of interest."""

    def __init__(self, env: LiftEnv, case: str, observation: Observation) -> None:
        self.env = env
        self.case = case
        self.observation = observation
        self.step = 0
        self.max_height_m = self._cube_height()
        self.entries: list[list[Any]] = []
        self.sliding: dict[str, list[float]] = {"pad": [], "table": [], "mesh": []}
        self.condim: dict[str, set[int]] = {"pad": set(), "table": set(), "mesh": set()}
        self.counts = {"pad": 0, "table": 0, "mesh": 0}
        left, right = env.pad_geom_ids
        self.pads = {left: "left", right: "right"}
        self.groups = {left: "pad", right: "pad", env.table_geom_id: "table"}
        for finger in (1, 2):
            self.groups[env.model.geom(f"gripper0_right_finger{finger}_collision").id] = "mesh"

    def act(self, phase: str, target: FloatArray, gripper: float) -> None:
        action = np.zeros(ACTION_DIM)
        error = target - self.observation["robot0_eef_pos"]
        action[:3] = np.clip(error / ACTION_SCALE_M, -1.0, 1.0)
        action[6] = gripper
        self.observation = self.env.step(action)
        self.step += 1
        self.max_height_m = max(self.max_height_m, self._cube_height())
        self._sample(phase)

    def move(self, phase: str, target: FloatArray, tolerance_m: float) -> None:
        for _ in range(MOVE_STEPS):
            if self._distance(target) <= tolerance_m:
                return
            self.act(phase, target, GRIPPER_OPEN)
        if self._distance(target) > tolerance_m:
            raise PhaseError(
                f"case {self.case}: phase {phase} ran out of {MOVE_STEPS} steps, "
                f"{self._distance(target):.6f} m from target (tolerance {tolerance_m} m)"
            )

    def _distance(self, target: FloatArray) -> float:
        return float(np.linalg.norm(target - self.observation["robot0_eef_pos"]))

    def _cube_height(self) -> float:
        return float(self.env.data.xpos[self.env.cube_body_id, 2]) - self.env.table_height_m

    def _sample(self, phase: str) -> None:
        data, cube = self.env.data, self.env.cube_geom_id
        for index in range(data.ncon):
            contact = data.contact[index]
            first, second = int(contact.geom1), int(contact.geom2)
            if cube not in (first, second):
                continue
            other = second if first == cube else first
            group = self.groups.get(other)
            if group is None:
                continue
            slides = [float(contact.friction[0]), float(contact.friction[1])]
            self.counts[group] += 1
            self.sliding[group].extend(slides)
            self.condim[group].add(int(contact.dim))
            if group == "pad":
                self.entries.append([self.step, phase, self.pads[other], *slides])

    def summary(self, group: str) -> dict[str, Any]:
        slides = self.sliding[group]
        return {
            "count": self.counts[group],
            "min_sliding": min(slides) if slides else None,
            "max_sliding": max(slides) if slides else None,
            "condim": sorted(self.condim[group]),
        }


def run_case(env: LiftEnv, name: str) -> dict[str, Any]:
    regime = matte_regime(env.hidden_cube) if name == "matte" else M2_TEST_GLOSSY
    observation = reset_attempt(env, regime, POSE)
    if name == "glossy_no_priority":
        env.model.geom_priority[env.cube_geom_id] = 0

    recorder = ContactRecorder(env, name, observation)
    grasp = observation["cube_pos"].copy()
    recorder.move("approach", grasp + [0.0, 0.0, HOVER_M], HOVER_TOLERANCE_M)
    recorder.move("descend", grasp, DESCEND_TOLERANCE_M)
    for _ in range(CLOSE_STEPS):
        recorder.act("close", grasp, GRIPPER_CLOSE)
    for _ in range(DWELL_STEPS):
        recorder.act("dwell", grasp, GRIPPER_CLOSE)
    for _ in range(LIFT_STEPS):
        recorder.act("lift", grasp + [0.0, 0.0, LIFT_M], GRIPPER_CLOSE)

    expected = EXPECTED[name][0]
    entries = recorder.entries
    steps = {side: {e[0] for e in entries if e[2] == side} for side in ("left", "right")}
    errors = [abs(slide - expected) for slide in recorder.sliding["pad"]]
    return {
        "name": name,
        "mass_kg": float(env.model.body_mass[env.cube_body_id]),
        "configured_sliding": float(env.model.geom_friction[env.cube_geom_id, 0]),
        "expected_sliding": expected,
        "cube_priority": int(env.model.geom_priority[env.cube_geom_id]),
        "max_cube_height_above_table_m": recorder.max_height_m,
        "both_pads_contact_steps": len(steps["left"] & steps["right"]),
        "pad_cube": {
            **recorder.summary("pad"),
            "count_left": sum(e[2] == "left" for e in entries),
            "count_right": sum(e[2] == "right" for e in entries),
            "max_abs_error": max(errors) if errors else None,
            "entries": entries,
        },
        "table_cube": recorder.summary("table"),
        "finger_mesh_cube": recorder.summary("mesh"),
    }


def failures(case: dict[str, Any]) -> list[str]:
    """Every missed criterion of one case, recomputed from the recorded values."""
    pad_expected, table_expected = EXPECTED[case["name"]]
    missed = []
    if case["both_pads_contact_steps"] < 1:
        missed.append("both pads never touched the cube at the same step")
    if not _group_matches(case["pad_cube"], pad_expected):
        missed.append(f"pad-cube sliding friction is not {pad_expected}")
    if not _group_matches(case["table_cube"], table_expected):
        missed.append(f"table-cube sliding friction is not {table_expected}")
    mesh = case["finger_mesh_cube"]
    # Finger-mesh contact is optional, and only the priority cases have a criterion for it.
    if case["cube_priority"] == 1 and mesh["count"] and not _group_matches(mesh, pad_expected):
        missed.append(f"finger-mesh sliding friction is not {pad_expected}")
    return missed


def _group_matches(group: dict[str, Any], expected: float) -> bool:
    return group["count"] > 0 and all(
        abs(group[key] - expected) <= TOLERANCE for key in ("min_sliding", "max_sliding")
    )


def main() -> int:
    env = make_lift_env(M2_TEST_SEED)
    try:
        cases = [run_case(env, name) for name in EXPECTED]
    except PhaseError as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 2
    finally:
        env.close()

    missed = {case["name"]: failures(case) for case in cases}
    passed = not any(missed.values())
    report = {
        "schema_version": 1,
        "command": COMMAND,
        "seed": M2_TEST_SEED,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "mujoco", "robosuite")},
        },
        "source_sha256": {
            Path(module.__file__).name: hashlib.sha256(
                Path(module.__file__).read_bytes()
            ).hexdigest()
            for module in (env_module, physics_module)
        },
        "cube_half_size_m": list(env.hidden_cube.half_size_m),
        "tolerance": TOLERANCE,
        "sampling": SAMPLING,
        "cases": cases,
        "passed": passed,
    }
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")

    for case in cases:
        pad = {key: value for key, value in case["pad_cube"].items() if key != "entries"}
        print(json.dumps({**case, "pad_cube": pad}))
        for reason in missed[case["name"]]:
            print(f"MISSED {case['name']}: {reason}")
    print(f"{'PASS' if passed else 'FAIL'} {ARTIFACT}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
