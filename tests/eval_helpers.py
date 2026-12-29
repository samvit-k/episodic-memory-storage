"""Shared builders for the M6 tests, and a metric reference that shares no code with the library.

The reference metrics are written from the table in the unpublished M6 specification. Only seeds
1060 and 1061 are ever simulated or scheduled. The other seed groups of a test config need numbers
of their own, because groups may not overlap: 1062 to 1064 are labels only.
"""

import csv
import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lift_helpers import FAMILIES, GRASPS, REGIMES, SEED, FakeLift
from memory_helpers import CAMEL, Attempt, reference_evidence, rows

from episodic_memory import Candidate, Context, Outcome
from episodic_memory.adapters.lift.outcome import OutcomeLabel
from episodic_memory.adapters.lift.regimes import LiftSetup, load_lift_setup
from episodic_memory.adapters.lift.runner import (
    make_run_config,
    replay_calibration,
    simulate_calibration,
)
from episodic_memory.storage.sqlite_store import SqliteStore

FINAL_SEEDS = (1060, 1061)
FROZEN_LABEL, BANDWIDTH_LABEL, REHEARSAL_LABEL = 1062, 1063, 1064
CONFIG = Path("configs/eval_final.toml")
MEMORY = ("vector", "flat", "graph")
ABLATIONS = (
    "no_finish",
    "no_recent_history",
    "shuffled_memory",
    "no_calibration",
    "critic_return_only",
    "critic_risk_only",
)
ONLINE = ("base", "finish_rule", *MEMORY, *ABLATIONS)
RUNS = tuple(("online", name) for name in ONLINE) + tuple(("frozen", name) for name in MEMORY)

# --- The config, transcribed from the M6 specification --------------------------------------------

BUDGET = {
    "max_evidence_records": 16,
    "seed_records": 8,
    "evidence_weight_cap": 8.0,
    "path_decay": 0.5,
    "return_weight": 0.7,
    "risk_weight": 0.9,
    "min_support": 3.0,
    "min_margin": 0.08,
    "max_conflict": 0.25,
}
CONDITIONS: list[dict[str, Any]] = [
    {"name": "base", "tracks": ["online"], "variant": "base"},
    {"name": "finish_rule", "tracks": ["online"], "variant": "finish_rule"},
    {"name": "vector", "tracks": ["online", "frozen"], "variant": "vector"},
    {"name": "flat", "tracks": ["online", "frozen"], "variant": "flat"},
    {"name": "graph", "tracks": ["online", "frozen"], "variant": "graph"},
    {"name": "no_finish", "tracks": ["online"], "variant": "graph", "drop_feature": "finish"},
    {
        "name": "no_recent_history",
        "tracks": ["online"],
        "variant": "graph",
        "drop_feature": "recent_history",
    },
    {
        "name": "shuffled_memory",
        "tracks": ["online"],
        "variant": "graph",
        "shuffle_outcomes": True,
    },
    {"name": "no_calibration", "tracks": ["online"], "variant": "graph", "calibrated": False},
    {
        "name": "critic_return_only",
        "tracks": ["online"],
        "variant": "graph",
        "critic_mode": "return_only",
    },
    {
        "name": "critic_risk_only",
        "tracks": ["online"],
        "variant": "graph",
        "critic_mode": "risk_only",
    },
]


def config_content(**changes: Any) -> dict[str, Any]:
    """A valid config for the test seeds. A change to a table is merged into it."""
    content: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "m6-test",
        "regimes": "configs/regimes.toml",
        "preregistration": ".pipeline/preregistration.md",
        "attempts_per_block": 3,
        "seeds": {
            "bandwidth": [BANDWIDTH_LABEL],
            "frozen_store": [FROZEN_LABEL],
            "rehearsal": REHEARSAL_LABEL,
            "final": list(FINAL_SEEDS),
        },
        "bandwidth": {"grid": [0.25, 0.5, 0.75, 1.0, 1.5], "min_median_support": 4.0},
        "frozen_store": {"path": "artifacts/m6/frozen_store/frozen.sqlite", "records": 64},
        "budget": dict(BUDGET),
        "bootstrap": {"resamples": 500, "seed": 6001},
        "matte_check": {"max_success_loss": 0.05, "max_extra_steps": 5.0},
        "condition": [dict(condition) for condition in CONDITIONS],
    }
    for name, value in changes.items():
        content[name] = content[name] | value if isinstance(value, dict) else value
    return content


def to_toml(content: Mapping[str, Any]) -> str:
    """Enough TOML for the config: scalars and lists, one level of tables, one array of tables."""

    def lines(table: Mapping[str, Any]) -> list[str]:
        return [f"{key} = {json.dumps(value)}" for key, value in table.items()]

    def nested(value: Any) -> bool:
        return isinstance(value, dict) or (
            isinstance(value, list) and bool(value) and isinstance(value[0], dict)
        )

    text = lines({key: value for key, value in content.items() if not nested(value)})
    for name, value in content.items():
        if isinstance(value, dict):
            text += [f"[{name}]", *lines(value)]
        elif nested(value):
            for table in value:
                text += [f"[[{name}]]", *lines(table)]
    return "\n".join(text) + "\n"


def write_config(path: Path, content: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_toml(content))
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- A temporary repository -----------------------------------------------------------------------


def git(root: Path, *arguments: str) -> str:
    """Git in a temporary repository, without the user's settings or hooks."""
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    done = subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *arguments],
        cwd=root,
        env=environment | {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout


def make_repository(root: Path) -> Path:
    """The files that a run's identity covers, with stand-ins for the sources."""
    (root / "src").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / ".pipeline").mkdir()
    (root / "src" / "library.py").write_text("VALUE = 1\n")
    (root / "src" / "schema.sql").write_text("SELECT 1;\n")
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (root / "uv.lock").write_text("version = 1\n")
    (root / ".gitignore").write_text("*.npz\n*.sqlite*\n*.lock\n!uv.lock\n")
    (root / ".pipeline" / "preregistration.md").write_text("# Preregistration\n")
    (root / ".pipeline" / "frozen.sha256").write_text("")
    shutil.copyfile(REGIMES, root / "configs" / "regimes.toml")
    git(root, "init", "-q", "-b", "main")
    return root


def freeze(root: Path, *names: str) -> None:
    """Append manifest entries, in the format of shasum."""
    with (root / ".pipeline" / "frozen.sha256").open("a") as manifest:
        for name in names:
            manifest.write(f"{sha256(root / name)}  {name}\n")


def commit_all(root: Path, message: str = "state") -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)


def copy_repository(source: Path, target: Path, *ignored: str) -> Path:
    """Copy a repository without some files, but with all of `.git`.

    Git keeps objects in directories such as `.git/objects/db`, so a pattern must not apply there.
    """
    matching = shutil.ignore_patterns(*ignored)

    def ignore(directory: str, names: list[str]) -> set[str]:
        inside_git = ".git" in Path(directory).relative_to(source).parts
        return set() if inside_git else set(matching(directory, names))

    shutil.copytree(source, target, ignore=ignore)
    return target


class LongFakeLift(FakeLift):
    """A `FakeLift` that keeps its counts, because whole seeds make its log too long to scan."""

    def __init__(self, patch: pytest.MonkeyPatch, labeler: Callable[[FakeLift], OutcomeLabel]):
        self.tally: Counter[str] = Counter()
        super().__init__(patch, labeler)

    def log(self, event: str, detail: Any) -> None:
        if self.fail_at == (event, self.tally[event]):
            raise self.error
        self.events.append((event, detail))
        self.tally[event] += 1

    def count(self, event: str) -> int:
        return self.tally[event]

    def clear(self) -> None:
        super().clear()
        self.tally.clear()


@contextmanager
def fake_lift(labeler: Callable[[FakeLift], OutcomeLabel]) -> Iterator[FakeLift]:
    """Fake attempts until the block ends. Waiting for the disk is skipped, to save time."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "fsync", lambda descriptor: None)
        yield LongFakeLift(patch, labeler)


def pose_dependent(fake: FakeLift) -> OutcomeLabel:
    """Every kind of override occurs: correct, harmful, and neutral with either outcome.

    The label depends only on the finish, the grasp and the pose, so it is paired across conditions.
    The limits are chosen so that slow lifts fail in no calibration of 1060 or 1061, only online.
    """
    x, y, _ = fake.observed["cube_pos"]
    if fake.regime.sliding_friction > 0.5:
        return OutcomeLabel.SUCCESS
    if fake.params.lift_speed_m > 0.01:
        return OutcomeLabel.SUCCESS if x > 0.01 else OutcomeLabel.SLIP_DURING_LIFT
    return OutcomeLabel.DROP_AFTER_LIFT if 0.018 < y < 0.0205 else OutcomeLabel.SUCCESS


def write_frozen_store(path: Path, setup: LiftSetup) -> None:
    """Calibration of seed 1060 under the label 1062, written with the committed M5 functions."""
    from episodic_memory import EpisodicMemory

    config = make_run_config(
        "base", FROZEN_LABEL, setup, experiment_id="m6-frozen-store", bandwidth=None
    )
    path.parent.mkdir(parents=True)
    store = SqliteStore(path, config)
    replay_calibration(EpisodicMemory(store, config), simulate_calibration(SEED, setup), GRASPS)
    store.finish_run()
    store.close()


def prepare_repository(root: Path, **changes: Any) -> Path:
    """A committed repository with a bandwidth, a frozen store and their hashes in the config.

    Call it inside `fake_lift`.
    """
    make_repository(root)
    selection = root / "artifacts" / "m6" / "bandwidth" / "selection.json"
    selection.parent.mkdir(parents=True)
    selection.write_text(json.dumps({"schema_version": 1, "selected": 0.5}, indent=1) + "\n")
    store = root / "artifacts" / "m6" / "frozen_store" / "frozen.sqlite"
    write_frozen_store(store, load_lift_setup(REGIMES))
    manifest = {
        "schema_version": 1,
        "command": "runner --build-frozen-store",
        "commit": "c" * 40,
        "versions": {},
        "source_sha256": "0" * 64,
        "regimes_sha256": sha256(REGIMES),
        "seeds": [FROZEN_LABEL],
        "source_runs": [row["run_id"] for row in rows(store, "SELECT run_id FROM runs")],
        "records": 64,
        "records_per_cell": {f"{f}/{name}": 8 for f in ("matte", "glossy") for name in FAMILIES},
        "sha256": sha256(store),
    }
    store.with_name("manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    content = config_content(**changes)
    content["bandwidth"] |= {"value": 0.5, "selection_sha256": sha256(selection)}
    content["frozen_store"] |= {"sha256": sha256(store)}
    write_config(root / CONFIG, content)
    freeze(root, "configs/regimes.toml", str(CONFIG), ".pipeline/preregistration.md")
    commit_all(root)
    return root


# --- Exports --------------------------------------------------------------------------------------

ATTEMPT_COLUMNS = (
    "track, condition, variant, seed, index, block_index, finish, condition_key, candidate_id, "
    "candidate_family, selector_source, override, outcome, return_value, steps, "
    "glossy_slip_before, winner_candidate_id, fallback_reason, support, margin, evidence_n, "
    "relevant_n, failure_hits, failure_possible, success_hits, success_possible, evidence_count, "
    "evidence_weight, retrieved_weight, filled_weight, capped_candidates, filled_n, "
    "filled_failures, evidence_key, audit_ok"
).split(", ")
OVERRIDE_COLUMNS = (
    "track, condition, seed, index, decision_id, finish, base_candidate_id, "
    "selected_candidate_id, base_final, selected_final, margin, base_return, base_risk, "
    "base_support, selected_return, selected_risk, selected_support, uncertainty, "
    "base_evidence_ids, selected_evidence_ids, graph_relations, outcome, base_outcome, effect, "
    "explanation"
).split(", ")
CALIBRATION_COLUMNS = (
    "seed, index, finish, candidate_id, candidate_family, outcome, return_value, steps, "
    "condition_key"
).split(", ")
TIMING_COLUMNS = "track, condition, seed, index, latency_ms, write_ms".split(", ")
RUN_COLUMNS = (
    "track, condition, variant, seed, run_id, config_hash, decisions, audits_ok, issues, "
    "database_bytes, trajectory_bytes, wall_s, peak_rss_bytes"
).split(", ")
EXPORTS = {
    "attempts.csv": ATTEMPT_COLUMNS,
    "overrides.csv": OVERRIDE_COLUMNS,
    "calibration.csv": CALIBRATION_COLUMNS,
    "timings.csv": TIMING_COLUMNS,
    "runs.csv": RUN_COLUMNS,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, columns: Sequence[str], table: Sequence[Mapping[str, Any]]) -> None:
    """The format of section 8: floats as repr, None as empty, booleans as 0 or 1."""

    def cell(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return str(int(value))
        return repr(value) if isinstance(value, float) else str(value)

    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([cell(row[name]) for name in columns] for row in table)


TEXT_COLUMNS = {
    "track",
    "condition",
    "variant",
    "finish",
    "condition_key",
    "candidate_id",
    "candidate_family",
    "selector_source",
    "outcome",
    "winner_candidate_id",
    "fallback_reason",
    "evidence_key",
    "run_id",
    "config_hash",
}


def typed(row: Mapping[str, str]) -> dict[str, Any]:
    """Text of attempts.csv, timings.csv or runs.csv to the types that a metric needs."""

    def value(name: str, cell: str) -> Any:
        if name in TEXT_COLUMNS:
            return cell or None
        return int(cell) if cell.lstrip("-").isdigit() else float(cell)

    return {name: value(name, cell) for name, cell in row.items()}


def rehash(seed_directory: Path, *names: str) -> None:
    """Make seed.json agree with changed exports, so that only deeper checks can object."""
    path = seed_directory / "seed.json"
    content = json.loads(path.read_text())
    for name in names:
        assert name in content["files"]
        content["files"][name] = sha256(seed_directory / name)
    path.write_text(json.dumps(content, indent=1) + "\n")


# --- Reference metrics ----------------------------------------------------------------------------


def percentile(values: Sequence[float], share: float) -> float:
    """Linear interpolation between the two nearest order statistics."""
    ordered = sorted(values)
    position = share * (len(ordered) - 1)
    below = math.floor(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (position - below) * (ordered[above] - ordered[below])


def reference_metrics(
    table: Sequence[Mapping[str, Any]],
    base: Sequence[Mapping[str, Any]],
    timings: Sequence[Mapping[str, Any]],
    run: Mapping[str, Any],
) -> dict[str, float | None]:
    """Section 6 in plain Python. Rows are mappings with typed values."""

    def share(part: float, whole: float) -> float | None:
        return part / whole if whole else None

    def mean(values: Sequence[float]) -> float:
        return math.fsum(values) / len(values)

    def success(scope: Sequence[Mapping[str, Any]]) -> float:
        return mean([row["outcome"] == "success" for row in scope])

    matte = [row for row in table if row["finish"] == "matte"]
    glossy = [row for row in table if row["finish"] == "glossy"]
    blocks = {k: [row for row in table if row["block_index"] == k] for k in (1, 2, 3, 4)}
    repeats = [
        row
        for row in glossy
        if row["outcome"] == "slip_during_lift" and row["glossy_slip_before"] >= 1
    ]
    waits, censored = [], 0
    for k in (2, 4):
        labels = [row["outcome"] for row in blocks[k]]
        censored += "success" not in labels
        waits.append(labels.index("success") if "success" in labels else len(labels))
    pairs = [(row, before["outcome"] == "success") for row, before in zip(table, base, strict=True)]
    overrides = [(row, base_ok) for row, base_ok in pairs if row["override"]]
    correct = sum(row["outcome"] == "success" and not ok for row, ok in overrides)
    harmful = sum(row["outcome"] != "success" and ok for row, ok in overrides)
    vetoes = sum(ok for _, ok in overrides)
    abstained = [row for row in table if row["fallback_reason"] not in (None, "memory_disabled")]
    memory = table[0]["variant"] in MEMORY

    def total(name: str) -> float:
        return math.fsum(row[name] for row in table)

    return {
        "success_rate": success(table),
        "success_matte": success(matte),
        "success_glossy": success(glossy),
        **{f"success_block_{k}": success(block) for k, block in blocks.items()},
        "repeated_slips": len(repeats),
        "repeated_slips_block_4": sum(row["block_index"] == 4 for row in repeats),
        "glossy_failures": sum(row["outcome"] != "success" for row in glossy),
        "attempts_to_recovery": mean(waits),
        "recovery_censored_blocks": censored,
        "return_mean": mean([row["return_value"] for row in table]),
        "return_matte": mean([row["return_value"] for row in matte]),
        "return_glossy": mean([row["return_value"] for row in glossy]),
        "steps_matte": mean([row["steps"] for row in matte]),
        "override_rate": len(overrides) / len(table) if memory else None,
        "correct_override_rate": share(correct, len(overrides)),
        "harmful_override_rate": share(harmful, len(overrides)),
        "false_veto_rate": share(vetoes, sum(ok for _, ok in pairs)) if memory else None,
        "abstention_rate": len(abstained) / len(table) if memory else None,
        "retrieval_precision": share(total("relevant_n"), total("evidence_n")),
        "failure_recall": share(total("failure_hits"), total("failure_possible")),
        "success_recall": share(total("success_hits"), total("success_possible")),
        "evidence_count": total("evidence_count") / len(table) if memory else None,
        "evidence_weight": total("evidence_weight") / len(table) if memory else None,
        "filled_weight": total("filled_weight") / len(table) if memory else None,
        "rerank_p50_ms": percentile([row["latency_ms"] for row in timings], 0.50),
        "rerank_p95_ms": percentile([row["latency_ms"] for row in timings], 0.95),
        "write_p50_ms": percentile([row["write_ms"] for row in timings], 0.50),
        "write_p95_ms": percentile([row["write_ms"] for row in timings], 0.95),
        "storage_bytes": run["database_bytes"] + run["trajectory_bytes"],
        "audit_completeness": run["audits_ok"] / run["decisions"],
    }


def reference_bootstrap(values: list[float], resamples: int, seed: int) -> tuple[float, float]:
    """Plain Python except for the prescribed random stream."""
    indices = np.random.default_rng(seed).integers(0, len(values), size=(resamples, len(values)))
    means = [math.fsum(values[i] for i in row) / len(values) for row in indices.tolist()]
    return percentile(means, 0.025), percentile(means, 0.975)


# The order of the table in section 6.
METRIC_NAMES = (
    "success_rate success_matte success_glossy success_block_1 success_block_2 success_block_3 "
    "success_block_4 repeated_slips repeated_slips_block_4 glossy_failures attempts_to_recovery "
    "recovery_censored_blocks return_mean return_matte return_glossy steps_matte override_rate "
    "correct_override_rate harmful_override_rate false_veto_rate abstention_rate "
    "retrieval_precision failure_recall success_recall evidence_count evidence_weight "
    "filled_weight rerank_p50_ms rerank_p95_ms write_p50_ms write_p95_ms storage_bytes "
    "audit_completeness"
).split()


# --- Reference scores from a database -------------------------------------------------------------


def stored_attempts(path: Path) -> dict[int, Attempt]:
    """Every decision of a database as a reference attempt."""
    return {
        row["decision_id"]: Attempt(
            Context(**json.loads(row["context_json"])),
            Candidate(
                row["candidate_id"],
                row["candidate_family"],
                json.loads(row["candidate_params_json"]),
                row["base_score"],
                row["base_rank"],
            ),
            Outcome(row["outcome"], row["failure_type"], row["return_value"], {}),
        )
        for row in rows(path, "SELECT * FROM decisions ORDER BY decision_id")
    }


def same_finish_everywhere(attempt: Attempt) -> Attempt:
    """With one finish everywhere, distance, match and context links say nothing about it."""
    context = dataclasses.replace(attempt.context, categorical={"finish": "matte"})
    return dataclasses.replace(attempt, context=context)


def without_history(attempt: Attempt) -> Attempt:
    context = dataclasses.replace(attempt.context, recent_outcomes=())
    return dataclasses.replace(attempt, context=context)


def reference_score(
    earlier: Mapping[int, Attempt],
    context: Context,
    candidate: Candidate,
    variant: str,
    *,
    donors: Mapping[int, int] | None = None,
    mode: str = "combined",
    bandwidth: float = 0.5,
) -> dict[str, Any]:
    """Evidence and final score of one candidate, from the frozen formulas in the plan."""
    records = reference_evidence(earlier, context, candidate, variant, bandwidth)
    judged = {i: earlier[donors[i] if donors else i].outcome for i in earlier}
    support = math.fsum(record.weight for record in records)
    value = risk = 0.0
    if support:
        value = math.fsum(
            r.weight * min(max(judged[r.decision_id].return_value, 0.0), 1.0) for r in records
        )
        value /= support
        risk = math.fsum(r.weight for r in records if judged[r.decision_id].label != "success")
        risk /= support
    final = candidate.base_score
    final += 0.0 if mode == "risk_only" else 0.7 * value
    final -= 0.0 if mode == "return_only" else 0.9 * risk
    return {
        "ids": [record.decision_id for record in records],
        "weights": [record.weight for record in records],
        "support": support,
        "remembered_return": value,
        "failure_risk": risk,
        "final_score": final,
    }


assert set(CAMEL) >= {"success", "slip_during_lift", "drop_after_lift"}  # labels of the fakes
