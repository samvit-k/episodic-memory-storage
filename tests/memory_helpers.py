"""Shared builders for the M4 tests, and a reference model that shares no code with the library.

The reference tables and formulas are copied by hand from the unpublished M4
specification, so a test that compares against them does not trust the production encoder,
distance, retrieval or evidence code.
"""

import dataclasses
import hashlib
import math
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from episodic_memory import Candidate, Context, EpisodicMemory, EvalMetadata, MemoryConfig, Outcome
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA, to_core_candidates
from episodic_memory.policies.scripted_grasp import GraspSetting, propose

MEMORY_VARIANTS = ("vector", "flat", "graph")
FAMILIES = ("standard", "offset", "yaw", "cautious")
SETTING_B = GraspSetting("B", 0.05, 2, 0.0075, 15)  # configs/regimes.toml

# --- Builders ------------------------------------------------------------------------------------


def lift_context(
    finish: str = "matte",
    *,
    rel_x: float = 0.02,
    rel_y: float = -0.03,
    yaw: float = 0.1,
    width: float = 0.08,
    recent: Sequence[str] = (),
) -> Context:
    gripper_x, gripper_y = -0.10, 0.01
    return Context(
        numeric={
            "cube_x_m": gripper_x + rel_x,
            "cube_y_m": gripper_y + rel_y,
            "gripper_x_m": gripper_x,
            "gripper_y_m": gripper_y,
            "gripper_z_m": 1.0,
            "rel_x_m": rel_x,
            "rel_y_m": rel_y,
            "cube_yaw_sin": math.sin(yaw),
            "cube_yaw_cos": math.cos(yaw),
            "gripper_width_m": width,
        },
        categorical={"finish": finish},
        recent_outcomes=tuple(recent),
    )


def lift_candidates() -> tuple[Candidate, ...]:
    return to_core_candidates(propose(SETTING_B))


def lift_candidate(candidate_id: str) -> Candidate:
    return next(c for c in lift_candidates() if c.candidate_id == candidate_id)


def make_config(variant: str = "graph", /, **changes: Any) -> MemoryConfig:
    values: dict[str, Any] = {
        "experiment_id": "exp",
        "run_id": "run",
        "variant": variant,
        "seed": 7,
        "pose_sequence_id": "poses-1",
        "regime_schedule_id": "schedule-1",
        "candidate_set_version": "lift-grasp-1",
        "feature_schema": LIFT_FEATURE_SCHEMA,
        "bandwidth": 0.5 if variant in MEMORY_VARIANTS else None,
        "software_versions": {"robosuite": "1.5.2", "mujoco": "3.3.0"},
    }
    return MemoryConfig(**(values | changes))


def make_outcome(label: str = "success", return_value: float | None = None) -> Outcome:
    success = label == "success"
    if return_value is None:
        return_value = 0.98 if success else -0.12
    return Outcome(
        label=label,
        failure_type=None if success else label,
        return_value=return_value,
        measurements={
            "max_cube_height_m": 0.06 if success else 0.01,
            "grasp_established": label != "missed_grasp",
            "hold_steps": 20 if success else 0,
        },
    )


def make_trajectory(scale: float = 1.0) -> dict[str, np.ndarray[Any, Any]]:
    return {
        "cube_height_m": scale * np.linspace(0.0, 0.06, 5),
        "gripper_command": np.array([-1, -1, 1, 1, 1], dtype=np.int8),
        "phase": np.array(["descend", "descend", "close", "lift", "hold"]),
    }


def make_metadata(**changes: Any) -> EvalMetadata:
    values: dict[str, Any] = {
        "episode_id": "episode-1",
        "block_index": 0,
        "phase": "calibration",
        "hidden_regime": "matte",
        "hidden_friction": 1.0,
        "hidden_mass_kg": 0.08,
        "hidden_cube_size_m": 0.021,
    }
    return EvalMetadata(**(values | changes))


@dataclass(frozen=True)
class Attempt:
    context: Context
    candidate: Candidate
    outcome: Outcome


def sole(candidate: Candidate) -> tuple[Candidate]:
    """A valid candidate set holding only this one."""
    return (dataclasses.replace(candidate, base_rank=1),)


def fill(
    memory: EpisodicMemory,
    attempts: Iterable[Attempt],
    *,
    candidates: Sequence[Candidate] | None = None,
    metadata: Sequence[EvalMetadata] | None = None,
) -> list[int]:
    """Record attempts through the public API, all as calibration. Returns the decision IDs.

    Without `candidates`, each attempt is ranked in a set of one, so any parameters can be stored.
    """
    ids = []
    for index, attempt in enumerate(attempts):
        ranked = memory.rerank(attempt.context, candidates or sole(attempt.candidate))
        ids.append(
            memory.record(
                ranked,
                attempt.outcome,
                make_trajectory(),
                executed_candidate_id=attempt.candidate.candidate_id,
                selector_source="calibration",
                eval_metadata=metadata[index] if metadata else None,
            )
        )
    return ids


def calibration_attempts() -> list[Attempt]:
    """8 attempts per family per finish. On glossy only the cautious family succeeds.

    Each attempt has its own cube position, so no two keys are equally far from a query at 0.02.
    """
    attempts = []
    for finish in ("matte", "glossy"):
        for index in range(8):
            context = lift_context(finish, rel_x=0.02 + 0.002 * index)
            for family in FAMILIES:
                success = finish == "matte" or family == "cautious"
                value = (0.95 if family == "cautious" else 0.98) if success else -0.12
                attempts.append(
                    Attempt(
                        context,
                        lift_candidate(f"{family}_{index % 3}"),
                        make_outcome("success" if success else "slip_during_lift", value),
                    )
                )
    return attempts


def random_attempts(
    seed: int, count: int, families: Sequence[str] = ("standard", "cautious")
) -> list[Attempt]:
    """Random attempts. About one in five repeats an earlier key, so distances tie."""
    rng = np.random.default_rng(seed)
    labels = ("success", "success", "slip_during_lift", "missed_grasp", "drop_after_lift")
    attempts: list[Attempt] = []
    for _ in range(count):
        label = labels[rng.integers(len(labels))]
        value = float(rng.uniform(0.95, 1.0) if label == "success" else rng.uniform(-0.25, 0.05))
        outcome = make_outcome(label, value)
        if attempts and rng.random() < 0.2:
            earlier = attempts[rng.integers(len(attempts))]
            attempts.append(Attempt(earlier.context, earlier.candidate, outcome))
            continue
        context = lift_context(
            ("matte", "glossy")[rng.integers(2)],
            rel_x=float(rng.uniform(-0.2, 0.2)),
            rel_y=float(rng.uniform(-0.2, 0.2)),
            yaw=float(rng.uniform(-math.pi, math.pi)),
            width=float(rng.uniform(0.0, 0.08)),
            recent=[labels[i] for i in rng.integers(len(labels), size=rng.integers(6))],
        )
        family = families[rng.integers(len(families))]
        params = {name: float(rng.uniform(low, high)) for name, low, high in PARAMETER_RANGES}
        candidate = dataclasses.replace(
            lift_candidate(f"{family}_{rng.integers(3)}"), params=params
        )
        attempts.append(Attempt(context, candidate, outcome))
    return attempts


# --- Database access -----------------------------------------------------------------------------


def rows(path: Path, sql: str, parameters: Sequence[Any] = ()) -> list[dict[str, Any]]:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in connection.execute(sql, parameters)]
    finally:
        connection.close()


def execute(path: Path, *statements: str) -> None:
    """Change a database behind the library's back, with foreign keys off."""
    connection = sqlite3.connect(path)
    try:
        for statement in statements:
            connection.execute(statement)
        connection.commit()
    finally:
        connection.close()


TABLES = ("runs", "decisions", "graph_nodes", "graph_edges", "audit_entries")


def table_contents(path: Path) -> dict[str, list[dict[str, Any]]]:
    return {table: rows(path, f"SELECT * FROM {table} ORDER BY 1") for table in TABLES}


def file_hashes(directory: Path, pattern: str = "*") -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob(pattern))
        if path.is_file()
    }


# --- Reference model -----------------------------------------------------------------------------

PARAMETER_RANGES = (
    ("offset_x_m", -0.015, 0.015),
    ("offset_y_m", -0.015, 0.015),
    ("yaw_rad", -math.pi / 4, math.pi / 4),
    ("approach_height_m", 0.05, 0.15),
    ("descend_speed_m", 0.0, 0.05),
    ("close_dwell_steps", 1.0, 30.0),
    ("lift_speed_m", 0.0, 0.05),
    ("lift_height_m", 0.03, 0.15),
    ("hold_steps", 1.0, 20.0),
)
COMPONENT_NAMES = (
    "finish=matte",
    "finish=glossy",
    "rel_x_m",
    "rel_y_m",
    "cube_yaw_sin",
    "cube_yaw_cos",
    "gripper_width_m",
    "recent:success",
    "recent:slip_during_lift",
    "family=standard",
    "family=offset",
    "family=yaw",
    "family=cautious",
    *(name for name, _, _ in PARAMETER_RANGES),
)
# finish 2/2 | pose 1/2 | yaw 0.5 each | width | history 0.25/2 | family 2/2 | parameters 1/9
WEIGHTS = (1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.25, 0.125, 0.125, *([1.0] * 4), *([1 / 9] * 9))


def reference_vector(context: Context, candidate: Candidate) -> list[float]:
    numeric = context.numeric
    return [
        float(context.categorical["finish"] == "matte"),
        float(context.categorical["finish"] == "glossy"),
        (numeric["rel_x_m"] + 0.2) / 0.4,
        (numeric["rel_y_m"] + 0.2) / 0.4,
        (numeric["cube_yaw_sin"] + 1) / 2,
        (numeric["cube_yaw_cos"] + 1) / 2,
        numeric["gripper_width_m"] / 0.08,
        sum(label == "success" for label in context.recent_outcomes) / 5,
        sum(label == "slip_during_lift" for label in context.recent_outcomes) / 5,
        *(float(candidate.action_family == family) for family in FAMILIES),
        *((candidate.params[name] - low) / (high - low) for name, low, high in PARAMETER_RANGES),
    ]


def reference_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Rounded to 12 decimals, so keys that are equally far in exact arithmetic tie."""
    squares = (w * (x - y) ** 2 for w, x, y in zip(WEIGHTS, a, b, strict=True))
    return round(math.sqrt(math.fsum(squares)), 12)


CAMEL = {
    "matte": "MatteCube",
    "glossy": "GlossyCube",
    "standard": "StandardGrasp",
    "offset": "OffsetGrasp",
    "yaw": "YawGrasp",
    "cautious": "CautiousGrasp",
    "success": "Success",
    "missed_grasp": "MissedGrasp",
    "slip_during_lift": "SlipDuringLift",
    "drop_after_lift": "DropAfterLift",
}


def reference_facts(attempt: Attempt) -> set[tuple[str, str]]:
    """The (relation, node ID) edges of one decision: 4 on success, 5 on failure."""
    label = attempt.outcome.label
    facts = {
        ("HAS_CONTEXT", f"ContextCue:{CAMEL[attempt.context.categorical['finish']]}"),
        ("ON_OBJECT", "ObjectType:Cube"),
        ("USED_ACTION", f"ActionFamily:{CAMEL[attempt.candidate.action_family]}"),
        ("HAD_OUTCOME", f"Outcome:{CAMEL[label]}"),
    }
    if label != "success":
        facts.add(("FAILED_WITH", f"FailureType:{CAMEL[label]}"))
    return facts


def reference_neighbors(
    attempts: Mapping[int, Attempt], context: Context, candidate: Candidate
) -> list[tuple[float, int]]:
    """Every attempt as (distance, decision ID), nearest first."""
    query = reference_vector(context, candidate)
    return sorted(
        (reference_distance(query, reference_vector(a.context, a.candidate)), decision_id)
        for decision_id, a in attempts.items()
    )


@dataclass(frozen=True)
class ReferenceRecord:
    decision_id: int
    hops: int
    distance: float
    weight: float


def reference_evidence(
    attempts: Mapping[int, Attempt],
    context: Context,
    candidate: Candidate,
    variant: str,
    bandwidth: float,
) -> list[ReferenceRecord]:
    """The evidence algorithm at its default budget: 16 records, 8 seeds, cap 8.0, decay 0.25."""
    own = {
        i: a for i, a in attempts.items() if a.candidate.action_family == candidate.action_family
    }
    near = reference_neighbors(own, context, candidate)
    limit = 16 if variant == "vector" else 8
    seeds, rest = near[:limit], near[limit:]
    filled: list[tuple[float, int]] = []
    if variant == "flat":
        filled = [n for n in rest if own[n[1]].context.categorical == context.categorical][:8]
    elif variant == "graph":

        def names(decision_id: int) -> set[str]:
            """Outcome:X and FailureType:X state one fact, so they count once per seed."""
            return {node.split(":", 1)[1] for _, node in reference_facts(own[decision_id])}

        def path_count(decision_id: int) -> int:
            return sum(len(names(decision_id) & names(seed)) for _, seed in seeds)

        # Every rest record shares at least the Cube and its family with every seed.
        filled = sorted(rest, key=lambda n: (-path_count(n[1]), n))[:8]
    raw = [(i, 0, d, math.exp(-(d**2) / (2 * bandwidth**2))) for d, i in seeds]
    raw += [(i, 2, d, 0.25 * math.exp(-(d**2) / (2 * bandwidth**2))) for d, i in filled]
    total = math.fsum(weight for *_, weight in raw)
    scale = 8.0 / total if total > 8.0 else 1.0
    return [ReferenceRecord(i, hops, d, w * scale) for i, hops, d, w in raw]
