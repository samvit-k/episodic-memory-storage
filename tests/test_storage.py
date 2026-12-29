"""Checklist 4.3: the SQLite schema, all-or-nothing writes, and the consistency check.

The schema comes from docs/design.md, the rest from the unpublished M4 specification.
"""

import dataclasses
import gc
import json
import os
import platform
import re
import shutil
import sqlite3
import struct
import warnings
import zipfile
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from memory_helpers import (
    Attempt,
    calibration_attempts,
    execute,
    file_hashes,
    fill,
    lift_candidate,
    lift_candidates,
    lift_context,
    make_config,
    make_metadata,
    make_outcome,
    make_trajectory,
    rows,
    table_contents,
)

import episodic_memory
from episodic_memory import (
    ConfigMismatchError,
    EpisodicMemory,
    SchemaMismatchError,
    StorageError,
    ValidationError,
)
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA
from episodic_memory.storage.sqlite_store import IssueKind, check_store

DESIGN = Path(__file__).resolve().parents[1] / "docs" / "design.md"
CONFIG = make_config("graph")
MASTER = "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
SLIP = make_outcome("slip_during_lift")


def design_sql() -> str:
    blocks = re.findall(r"^```sql\n(.*?)^```$", DESIGN.read_text(), re.MULTILINE | re.DOTALL)
    assert len(blocks) == 1
    return str(blocks[0])


@pytest.fixture
def path(tmp_path: Path) -> Path:
    directory = tmp_path / "store"
    directory.mkdir()
    return directory / "memory.db"


def npz(path: Path, decision_id: int) -> Path:
    return path.parent / f"{path.name}_trajectories" / f"{decision_id:08d}.npz"


# --- Schema and open -----------------------------------------------------------------------------


def test_schema_file_equals_the_design() -> None:
    schema = Path(episodic_memory.__file__).parent / "storage" / "schema.sql"
    assert schema.read_bytes() == design_sql().encode()
    assert design_sql().endswith(";\n")


def test_created_database_equals_the_design(path: Path) -> None:
    EpisodicMemory.open(path, CONFIG)
    design = sqlite3.connect(":memory:")
    design.executescript(design_sql())
    expected = design.execute(MASTER).fetchall()
    assert [tuple(row.values()) for row in rows(path, MASTER)] == expected
    tables = {row["name"] for row in rows(path, MASTER) if row["type"] == "table"}
    assert tables == {"runs", "decisions", "graph_nodes", "graph_edges", "audit_entries"}
    assert rows(path, "PRAGMA user_version") == [{"user_version": 1}]
    assert rows(path, "PRAGMA journal_mode") == [{"journal_mode": "delete"}]


def test_run_row(path: Path) -> None:
    EpisodicMemory.open(path, CONFIG)
    (run,) = rows(path, "SELECT * FROM runs")
    assert datetime.fromisoformat(run.pop("started_at")).utcoffset() == timedelta(0)
    assert json.loads(run.pop("software_versions_json")) == {
        "robosuite": "1.5.2",
        "mujoco": "3.3.0",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sqlite": sqlite3.sqlite_version,
        "episodic_memory": episodic_memory.__version__,
    }
    assert run == {
        "run_id": "run",
        "experiment_id": "exp",
        "variant": "graph",
        "memory_mode": "online",
        "seed": 7,
        "pose_sequence_id": "poses-1",
        "regime_schedule_id": "schedule-1",
        "config_json": CONFIG.to_json(),
        "config_hash": CONFIG.config_hash,
        "candidate_set_version": "lift-grasp-1",
        "feature_schema_version": "lift-features-1",
        "critic_version": "critic-1",
        "status": "running",
        "finished_at": None,
    }


def test_reopening_resumes_the_run(path: Path) -> None:
    attempts = calibration_attempts()[:3]
    assert fill(EpisodicMemory.open(path, CONFIG), attempts) == [1, 2, 3]
    assert fill(EpisodicMemory.open(str(path), CONFIG), attempts) == [4, 5, 6]
    stored = rows(path, "SELECT * FROM decisions ORDER BY decision_id")
    assert [row["attempt_index"] for row in stored] == [0, 1, 2, 3, 4, 5]
    assert len(rows(path, "SELECT * FROM runs")) == 1
    assert check_store(path, CONFIG) == ()


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"bandwidth": 0.75}, ConfigMismatchError),
        ({"variant": "flat"}, ConfigMismatchError),
        ({"seed": 8}, ConfigMismatchError),
        (
            {"feature_schema": dataclasses.replace(LIFT_FEATURE_SCHEMA, version="lift-features-2")},
            SchemaMismatchError,
        ),
    ],
)
def test_reopening_a_run_with_another_config_is_refused(
    path: Path, changes: dict[str, Any], error: type[Exception]
) -> None:
    fill(EpisodicMemory.open(path, CONFIG), calibration_attempts()[:1])
    before = table_contents(path)
    with pytest.raises(error):
        EpisodicMemory.open(path, dataclasses.replace(CONFIG, **changes))
    assert table_contents(path) == before


@pytest.mark.parametrize(
    "statement",
    [
        "PRAGMA user_version = 2",
        "CREATE TABLE extra (x)",
        "DROP INDEX idx_graph_edges_decision",
        "ALTER TABLE decisions ADD COLUMN note TEXT",
    ],
)
def test_another_database_schema_is_refused(path: Path, statement: str) -> None:
    EpisodicMemory.open(path, CONFIG)
    execute(path, statement)
    before = file_hashes(path.parent)
    with pytest.raises(SchemaMismatchError):
        EpisodicMemory.open(path, CONFIG)
    assert file_hashes(path.parent) == before


@pytest.mark.parametrize("change", ["feature_schema_version = 'x'", "vector_dim = 21"])
def test_a_stored_row_of_another_feature_schema_is_refused(path: Path, change: str) -> None:
    fill(EpisodicMemory.open(path, CONFIG), calibration_attempts()[:2])
    execute(path, f"UPDATE decisions SET {change} WHERE decision_id = 2")
    with pytest.raises(SchemaMismatchError):
        EpisodicMemory.open(path, CONFIG).rerank(lift_context(), lift_candidates())


def test_unusable_paths_raise_storage_error(tmp_path: Path) -> None:
    with pytest.raises(StorageError) as missing:
        EpisodicMemory.open(tmp_path / "missing" / "memory.db", CONFIG)
    assert missing.value.__cause__ is not None
    assert not (tmp_path / "missing").exists()
    text = tmp_path / "notes.db"
    text.write_text("this is not a database\n" * 100)
    with pytest.raises(StorageError) as garbage:
        EpisodicMemory.open(text, CONFIG)
    assert isinstance(garbage.value.__cause__, sqlite3.Error)


# --- What a commit writes ------------------------------------------------------------------------


def test_every_column_of_a_calibration_attempt(path: Path) -> None:
    """Record 1 is a matte fast success. Record 2 executes cautious_0 instead of the base choice.

    At record 2 every standard candidate has record 1 as evidence. It is at distance 0 from
    standard_0, so that support is 1: too low. The cautious family has no evidence.
    """
    memory = EpisodicMemory.open(path, CONFIG)
    context = lift_context("matte", recent=("success",))
    fill(memory, [Attempt(context, lift_candidate("standard_0"), make_outcome())])
    ranked = memory.rerank(context, lift_candidates())
    decision_id = memory.record(
        ranked,
        SLIP,
        make_trajectory(),
        executed_candidate_id="cautious_0",
        selector_source="calibration",
        eval_metadata=make_metadata(block_index=3, episode_id="e-9"),
    )
    assert decision_id == 2
    row = rows(path, "SELECT * FROM decisions WHERE decision_id = 2")[0]
    created = row.pop("created_at")
    assert datetime.fromisoformat(created).utcoffset() == timedelta(0)
    assert len(row.pop("vector_blob")) == 22 * 8
    assert json.loads(row.pop("context_json")) == {
        "schema_version": "context-1",
        "numeric": dict(context.numeric),
        "categorical": {"finish": "matte"},
        "recent_outcomes": ["success"],
    }
    assert json.loads(row.pop("candidate_params_json")) == {
        "offset_x_m": 0.0,
        "offset_y_m": 0.0,
        "yaw_rad": 0.0,
        "approach_height_m": 0.10,
        "descend_speed_m": 0.04,
        "close_dwell_steps": 15,
        "lift_speed_m": 0.0075,
        "lift_height_m": 0.06,
        "hold_steps": 20,
    }
    assert row == {
        "decision_id": 2,
        "run_id": "run",
        "episode_id": "e-9",
        "attempt_index": 1,
        "block_index": 3,
        "phase": "calibration",
        "selector_source": "calibration",
        "finish": "matte",
        "candidate_id": "cautious_0",
        "candidate_family": "cautious",
        "base_score": 0.65,
        "base_rank": 10,
        "final_score": 0.65,
        "override": 0,
        "retrieved_decision_ids_json": "[]",
        "expanded_decision_ids_json": "[]",
        "evidence_weight_total": 0.0,
        "outcome": "slip_during_lift",
        "failure_type": "slip_during_lift",
        "return_value": -0.12,
        "max_cube_height_m": 0.01,
        "grasp_established": 1,
        "hold_steps": 0,
        "trajectory_path": "memory.db_trajectories/00000002.npz",
        "vector_dim": 22,
        "feature_schema_version": "lift-features-1",
        "candidate_set_version": "lift-grasp-1",
        "critic_version": "critic-1",
        "seed": 7,
        "pose_sequence_id": "poses-1",
        "regime_schedule_id": "schedule-1",
        "hidden_regime": "matte",
        "hidden_friction": 1.0,
        "hidden_mass_kg": 0.08,
        "hidden_cube_size_m": 0.021,
    }

    audit = rows(path, "SELECT * FROM audit_entries WHERE decision_id = 2")[0]
    families = {c.candidate_id: c.action_family for c in lift_candidates()}
    seen = {name: [1] if family == "standard" else [] for name, family in families.items()}
    assert json.loads(audit["retrieved_decision_ids_json"]) == seen
    assert json.loads(audit["expanded_decision_ids_json"]) == dict.fromkeys(families, [])
    assert json.loads(audit["graph_paths_json"]) == dict.fromkeys(families, [])
    scores = json.loads(audit["candidate_scores_json"])
    assert set(scores) == {"schema_version", "critic", "candidates"}
    assert scores["schema_version"] == "audit-1"
    assert scores["critic"] == {
        "mode": "combined",
        "winner_candidate_id": None,
        "selected_candidate_id": "standard_0",
        "override": False,
        "fallback_reason": "low_support",
        "support": pytest.approx(1.0),
        "margin": 0.0,
        "uncertainty": 0.0,
    }
    first = next(c for c in scores["candidates"] if c["candidate_id"] == "standard_0")
    assert first == {
        "candidate_id": "standard_0",
        "action_family": "standard",
        "base_score": 1.0,
        "base_rank": 1,
        "remembered_return": pytest.approx(0.98),
        "failure_risk": 0.0,
        "support": pytest.approx(1.0),
        "uncertainty": 0.0,
        "final_score": pytest.approx(1.686),  # 1 + 0.7 * 0.98
        "retrieved_count": 1,
        "expanded_count": 0,
        "evidence_count": 1,
        "evidence_weight": pytest.approx(1.0),
        "evidence": [
            {"decision_id": 1, "distance": pytest.approx(0.0, abs=1e-9), "weight": 1.0, "hops": 0}
        ],
    }
    assert len(scores["candidates"]) == 12
    expected = {
        "run_id": "run",
        "base_candidate_id": "standard_0",
        "selected_candidate_id": "cautious_0",
        "selector_source": "calibration",
        "override": 0,
        "fallback_reason": "low_support",
        "support": pytest.approx(1.0),
        "margin": 0.0,
        "evidence_count": 0,
        "evidence_weight_total": 0.0,
        "latency_ms": ranked.latency_ms,
    }
    assert {column: audit[column] for column in expected} == expected


def test_metadata_defaults(path: Path) -> None:
    memory = EpisodicMemory.open(path, CONFIG)
    fill(memory, calibration_attempts()[:2])
    row = rows(path, "SELECT * FROM decisions WHERE decision_id = 2")[0]
    assert (row["episode_id"], row["block_index"], row["phase"]) == ("run:1", -1, "unspecified")
    assert row["hidden_regime"] == "unspecified"
    assert {row[c] for c in ("hidden_friction", "hidden_mass_kg", "hidden_cube_size_m")} == {-1.0}


def test_graph_nodes_and_edges(path: Path) -> None:
    fast = lift_candidate("standard_0")
    attempts = [
        Attempt(lift_context("matte"), fast, make_outcome()),
        Attempt(lift_context("glossy"), fast, SLIP),
    ]
    fill(EpisodicMemory.open(path, CONFIG), attempts)
    nodes = rows(path, "SELECT node_id, node_type, name, decision_id FROM graph_nodes")
    assert {tuple(node.values()) for node in nodes} == {
        ("Decision:1", "Decision", "1", 1),
        ("Decision:2", "Decision", "2", 2),
        ("ContextCue:MatteCube", "ContextCue", "MatteCube", None),
        ("ContextCue:GlossyCube", "ContextCue", "GlossyCube", None),
        ("ObjectType:Cube", "ObjectType", "Cube", None),
        ("ActionFamily:StandardGrasp", "ActionFamily", "StandardGrasp", None),
        ("Outcome:Success", "Outcome", "Success", None),
        ("Outcome:SlipDuringLift", "Outcome", "SlipDuringLift", None),
        ("FailureType:SlipDuringLift", "FailureType", "SlipDuringLift", None),
    }
    edges = rows(
        path, "SELECT decision_id, source_node_id, relation, target_node_id FROM graph_edges"
    )
    assert sorted(tuple(edge.values()) for edge in edges) == [
        (1, "Decision:1", "HAD_OUTCOME", "Outcome:Success"),
        (1, "Decision:1", "HAS_CONTEXT", "ContextCue:MatteCube"),
        (1, "Decision:1", "ON_OBJECT", "ObjectType:Cube"),
        (1, "Decision:1", "USED_ACTION", "ActionFamily:StandardGrasp"),
        (2, "Decision:2", "FAILED_WITH", "FailureType:SlipDuringLift"),
        (2, "Decision:2", "HAD_OUTCOME", "Outcome:SlipDuringLift"),
        (2, "Decision:2", "HAS_CONTEXT", "ContextCue:GlossyCube"),
        (2, "Decision:2", "ON_OBJECT", "ObjectType:Cube"),
        (2, "Decision:2", "USED_ACTION", "ActionFamily:StandardGrasp"),
    ]


def test_trajectory_round_trips_without_pickle(path: Path) -> None:
    memory = EpisodicMemory.open(path, CONFIG)
    # "file" is also the first parameter of numpy's savez, so passing names as keywords breaks.
    trajectory = {**make_trajectory(), "file": np.arange(3), "empty": np.empty((0, 7))}
    memory.record(memory.rerank(lift_context(), lift_candidates()), make_outcome(), trajectory)
    with np.load(npz(path, 1), allow_pickle=False) as saved:
        assert set(saved.files) == set(trajectory)
        for name, array in trajectory.items():
            assert saved[name].dtype == array.dtype
            assert np.array_equal(saved[name], array)


def test_the_trajectory_is_complete_and_synced_before_it_gets_its_name(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Temp file, fsync, rename, then the rows. A crash at the rename leaves only the temp file."""
    memory = EpisodicMemory.open(path, CONFIG)
    ranked = memory.rerank(lift_context(), lift_candidates())
    events: list[str] = []
    fsync, replace = os.fsync, os.replace

    def watched_fsync(descriptor: int) -> None:
        events.append("fsync")
        fsync(descriptor)

    def watched_replace(source: Any, target: Any) -> None:
        events.append("replace")
        assert (Path(source).name, Path(target).name) == (".00000001.npz.tmp", "00000001.npz")
        assert not Path(target).exists()
        with np.load(source, allow_pickle=False) as saved:
            assert np.array_equal(saved["cube_height_m"], make_trajectory()["cube_height_m"])
        assert rows(path, "SELECT * FROM decisions") == []
        replace(source, target)

    monkeypatch.setattr(os, "fsync", watched_fsync)
    monkeypatch.setattr(os, "replace", watched_replace)
    memory.record(ranked, make_outcome(), make_trajectory())
    assert events == ["fsync", "replace"]


def test_databases_with_the_same_stem_keep_separate_trajectories(path: Path) -> None:
    paths = [path.with_name("run.db"), path.with_name("run.sqlite")]
    for scale, database in enumerate(paths, start=1):
        memory = EpisodicMemory.open(database, CONFIG)
        ranked = memory.rerank(lift_context(), lift_candidates())
        assert memory.record(ranked, make_outcome(), make_trajectory(scale)) == 1
    for scale, database in enumerate(paths, start=1):
        (row,) = rows(database, "SELECT trajectory_path FROM decisions")
        with np.load(path.parent / row["trajectory_path"], allow_pickle=False) as saved:
            assert np.array_equal(saved["cube_height_m"], make_trajectory(scale)["cube_height_m"])
        assert check_store(database, CONFIG) == ()
    assert set(file_hashes(path.parent, "*.npz")) == {
        "run.db_trajectories/00000001.npz",
        "run.sqlite_trajectories/00000001.npz",
    }


def test_two_runs_share_a_file(path: Path) -> None:
    """IDs are file-wide, attempt indices per run, and neither run sees the other's as orphans."""
    other_config = dataclasses.replace(CONFIG, run_id="other")
    mine, other = EpisodicMemory.open(path, CONFIG), EpisodicMemory.open(path, other_config)
    attempts = calibration_attempts()
    assert fill(mine, attempts[:2]) == [1, 2]
    assert fill(other, attempts[:2]) == [3, 4]
    assert fill(mine, attempts[2:3]) == [5]
    stored = rows(path, "SELECT * FROM decisions ORDER BY decision_id")
    assert [(r["run_id"], r["attempt_index"]) for r in stored] == [
        ("run", 0),
        ("run", 1),
        ("other", 0),
        ("other", 1),
        ("run", 2),
    ]
    assert check_store(path, CONFIG) == check_store(path, other_config) == ()


# --- Failed writes -------------------------------------------------------------------------------


def abort_on(table: str, when: str = "") -> str:
    return (
        f"CREATE TRIGGER injected BEFORE INSERT ON {table} {when} "
        "BEGIN SELECT RAISE(ABORT, 'injected'); END"
    )


TRIGGERS = {
    "decision": abort_on("decisions"),
    "first node": abort_on("graph_nodes"),
    "decision node": abort_on("graph_nodes", "WHEN NEW.node_type = 'Decision'"),
    "first edge": abort_on("graph_edges"),
    "last edge": abort_on("graph_edges", "WHEN NEW.relation = 'FAILED_WITH'"),
    "audit": abort_on("audit_entries"),
}


@pytest.mark.parametrize("point", [*TRIGGERS, "fsync", "replace", "commit", "write lock"])
def test_a_failed_write_leaves_nothing_and_can_be_retried(
    path: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    memory = EpisodicMemory.open(path, CONFIG)
    context, candidates = lift_context("glossy"), lift_candidates()
    fill(memory, [Attempt(lift_context("matte"), lift_candidate("standard_0"), make_outcome())])
    ranked = memory.rerank(context, candidates)
    tables, files = table_contents(path), file_hashes(path.parent, "*.npz")
    assert len(files) == 1

    reader = sqlite3.connect(path, isolation_level=None)
    if point in TRIGGERS:
        execute(path, TRIGGERS[point])
    elif point == "commit":  # an open read transaction blocks the final lock
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM decisions").fetchall()
    elif point == "write lock":  # another writer is active when record starts
        reader.execute("BEGIN IMMEDIATE")
    else:

        def broken(*_: Any, **__: Any) -> None:
            raise OSError(28, "injected")

        monkeypatch.setattr(os, point, broken)

    with pytest.raises(StorageError) as failure:
        memory.record(ranked, SLIP, make_trajectory())
    cause = failure.value.__cause__
    assert isinstance(cause, OSError if point in ("fsync", "replace") else sqlite3.Error)
    assert ("locked" if point in ("commit", "write lock") else "injected") in str(cause)

    monkeypatch.undo()
    reader.close()
    if point in TRIGGERS:
        execute(path, "DROP TRIGGER injected")
    assert table_contents(path) == tables
    assert file_hashes(path.parent, "*.npz") == files
    leftovers = {name for name in file_hashes(path.parent) if name not in files}
    assert leftovers == {"memory.db"}, "a temporary or journal file was left"
    assert check_store(path, CONFIG) == ()
    assert memory.rerank(context, candidates) == ranked

    assert memory.record(ranked, SLIP, make_trajectory()) == 2
    assert check_store(path, CONFIG) == ()
    assert len(rows(path, "SELECT * FROM decisions")) == 2


@pytest.mark.parametrize("name", ["max_cube_height_m", "grasp_established", "hold_steps"])
def test_a_missing_measurement_is_rejected_before_any_write(path: Path, name: str) -> None:
    memory = EpisodicMemory.open(path, CONFIG)
    ranked = memory.rerank(lift_context(), lift_candidates())
    before = file_hashes(path.parent)
    outcome = make_outcome()
    fewer = {key: value for key, value in outcome.measurements.items() if key != name}
    with pytest.raises(ValidationError):
        memory.record(ranked, dataclasses.replace(outcome, measurements=fewer), make_trajectory())
    assert file_hashes(path.parent) == before
    assert memory.record(ranked, outcome, make_trajectory()) == 1


def test_hold_steps_must_fit_the_column(path: Path) -> None:
    """SQLite integers end at 2**63 - 1. The largest float below 2**63 is 2**63 - 1024."""
    memory = EpisodicMemory.open(path, CONFIG)
    ranked = memory.rerank(lift_context(), lift_candidates())
    outcome, before = make_outcome(), file_hashes(path.parent)

    def with_steps(steps: float) -> Any:
        return dataclasses.replace(
            outcome, measurements={**outcome.measurements, "hold_steps": steps}
        )

    for steps in (2.0**63, 1e300):
        with pytest.raises(ValidationError):
            memory.record(ranked, with_steps(steps), make_trajectory())
        assert file_hashes(path.parent) == before
    assert memory.record(ranked, with_steps(2.0**63 - 1024), make_trajectory()) == 1
    assert rows(path, "SELECT hold_steps FROM decisions") == [{"hold_steps": 2**63 - 1024}]


@pytest.mark.parametrize("text", ["", "{", "not json"])
def test_unreadable_stored_context_raises_storage_error(path: Path, text: str) -> None:
    fill(EpisodicMemory.open(path, CONFIG), calibration_attempts()[:2])
    execute(path, f"UPDATE decisions SET context_json = '{text}' WHERE decision_id = 2")
    memory = EpisodicMemory.open(path, CONFIG)
    with pytest.raises(StorageError) as failure:
        memory.rerank(lift_context(), lift_candidates())
    assert failure.value.__cause__ is not None


def test_an_unmappable_finish_is_rejected_before_any_write(path: Path) -> None:
    """The core accepts any declared category; only the storage mapping knows matte and glossy."""
    finish, *others = LIFT_FEATURE_SCHEMA.groups
    wider = dataclasses.replace(finish, values=("matte", "glossy", "satin"))
    schema = dataclasses.replace(LIFT_FEATURE_SCHEMA, version="wide-1", groups=(wider, *others))
    memory = EpisodicMemory.open(path, make_config("graph", feature_schema=schema))
    ranked = memory.rerank(lift_context("satin"), lift_candidates())
    before = file_hashes(path.parent)
    with pytest.raises(ValidationError):
        memory.record(ranked, make_outcome(), make_trajectory())
    assert file_hashes(path.parent) == before


def test_a_trajectory_left_by_a_crash_is_invisible_and_overwritten(path: Path) -> None:
    memory = EpisodicMemory.open(path, CONFIG)
    fill(memory, calibration_attempts()[:1])
    expected = memory.rerank(lift_context(), lift_candidates())
    orphan = npz(path, 2)
    orphan.write_bytes(b"left by a crash between the rename and the commit")
    memory = EpisodicMemory.open(path, CONFIG)
    ranked = memory.rerank(lift_context(), lift_candidates())
    assert ranked == expected
    assert [issue.kind for issue in check_store(path, CONFIG)] == [IssueKind.ORPHAN_FILE]
    assert memory.record(ranked, make_outcome(), make_trajectory()) == 2
    assert check_store(path, CONFIG) == ()
    with np.load(orphan, allow_pickle=False) as saved:
        assert np.array_equal(saved["cube_height_m"], make_trajectory()["cube_height_m"])


# --- Consistency check ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def good_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """24 attempts, so later ones have both retrieved and expanded evidence."""
    path = tmp_path_factory.mktemp("good") / "memory.db"
    attempts = calibration_attempts()
    fast = [a for a in attempts if a.candidate.action_family == "standard"]
    fill(EpisodicMemory.open(path, CONFIG), attempts[-8:] + fast, candidates=lift_candidates())
    return path


@pytest.fixture
def store_copy(good_store: Path, tmp_path: Path) -> Path:
    shutil.copytree(good_store.parent, tmp_path / "copy")
    return tmp_path / "copy" / "memory.db"


def truncate(path: Path) -> None:
    file = npz(path, 5)
    file.write_bytes(file.read_bytes()[:-40])


def corrupt_member(path: Path) -> None:
    """The archive still opens and lists its arrays, but the data of one fails its CRC."""
    file = npz(path, 5)
    with zipfile.ZipFile(file) as archive:
        member = archive.getinfo("cube_height_m.npy")
    data = bytearray(file.read_bytes())
    # The local header is 30 bytes plus the name and extra fields, whose lengths it holds at 26.
    lengths = struct.unpack_from("<HH", data, member.header_offset + 26)
    data[member.header_offset + 30 + sum(lengths) + member.compress_size - 4] ^= 0xFF
    file.write_bytes(data)


def set_blob(value: bytes) -> str:
    return f"UPDATE decisions SET vector_blob = x'{value.hex()}' WHERE decision_id = 5"


GRAPH_EDGE = "DELETE FROM graph_edges WHERE decision_id = 5 AND relation = "

# name: (damage as SQL or a function, the only kinds that may be reported)
DAMAGE: dict[str, tuple[str | Callable[[Path], None], IssueKind]] = {
    "zeroed blob": (set_blob(bytes(176)), IssueKind.VECTOR),
    "short blob": (set_blob(bytes(168)), IssueKind.VECTOR),
    "nan blob": (set_blob(np.full(22, np.nan).tobytes()), IssueKind.VECTOR),
    "context edited after the fact": (
        "UPDATE decisions SET context_json = "
        "json_set(context_json, '$.numeric.gripper_width_m', 0.05) WHERE decision_id = 5",
        IssueKind.VECTOR,
    ),
    "unreadable context": (
        "UPDATE decisions SET context_json = '{' WHERE decision_id = 5",
        IssueKind.VECTOR,
    ),
    "deleted context edge": (GRAPH_EDGE + "'HAS_CONTEXT'", IssueKind.GRAPH),
    "deleted outcome edge": (GRAPH_EDGE + "'HAD_OUTCOME'", IssueKind.GRAPH),
    "edge to the wrong node": (
        "UPDATE graph_edges SET target_node_id = 'ActionFamily:CautiousGrasp' "
        "WHERE decision_id = (SELECT max(decision_id) FROM decisions) AND relation = 'USED_ACTION'",
        IssueKind.GRAPH,
    ),
    "deleted audit row": ("DELETE FROM audit_entries WHERE decision_id = 5", IssueKind.AUDIT),
    "audit disagrees": (
        "UPDATE audit_entries SET selected_candidate_id = 'yaw_2' WHERE decision_id = 24",
        IssueKind.AUDIT,
    ),
    "missing trajectory": (lambda path: npz(path, 5).unlink(), IssueKind.TRAJECTORY),
    "truncated trajectory": (truncate, IssueKind.TRAJECTORY),
    "corrupt array": (corrupt_member, IssueKind.TRAJECTORY),
    "orphan trajectory": (lambda path: npz(path, 99).write_bytes(b"x"), IssueKind.ORPHAN_FILE),
    "temporary file": (
        lambda path: npz(path, 99).with_name(".00000099.npz.tmp").write_bytes(b"x"),
        IssueKind.ORPHAN_FILE,
    ),
}


def test_a_good_store_is_consistent_and_the_check_is_read_only(store_copy: Path) -> None:
    before = file_hashes(store_copy.parent)
    assert check_store(store_copy, CONFIG) == ()
    assert file_hashes(store_copy.parent) == before


@pytest.mark.parametrize("name", DAMAGE)
def test_damage_is_reported_as_its_kind(store_copy: Path, name: str) -> None:
    damage, kind = DAMAGE[name]
    if isinstance(damage, str):
        execute(store_copy, damage)
    else:
        damage(store_copy)
    before = file_hashes(store_copy.parent)
    issues = check_store(store_copy, CONFIG)
    assert {issue.kind for issue in issues} == {kind}, issues
    assert all(issue.detail for issue in issues)
    if kind is not IssueKind.ORPHAN_FILE:
        assert {issue.decision_id for issue in issues} <= {5, 24}
        assert None not in {issue.decision_id for issue in issues}
    assert file_hashes(store_copy.parent) == before


def test_checking_a_truncated_trajectory_closes_the_file(store_copy: Path) -> None:
    """An unclosed file warns from its finalizer, where "error" filters cannot raise.

    So the warnings are recorded, and garbage is collected before they are read.
    """
    truncate(store_copy)
    gc.collect()  # files left open by earlier tests must not count here
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        issues = check_store(store_copy, CONFIG)
        gc.collect()
    assert [(issue.kind, issue.decision_id) for issue in issues] == [(IssueKind.TRAJECTORY, 5)]
    assert [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)] == []


@pytest.mark.parametrize("evidence_id", [999, 24, 23], ids=["unknown", "itself", "swapped"])
def test_evidence_must_be_an_earlier_decision(store_copy: Path, evidence_id: int) -> None:
    """The last case edits record 22, so 23 exists but came later."""
    decision_id = 22 if evidence_id == 23 else 24
    (row,) = rows(store_copy, "SELECT * FROM decisions WHERE decision_id = ?", [decision_id])
    name = row["candidate_id"]
    lists = f"json_array({evidence_id})"
    execute(
        store_copy,
        f"UPDATE decisions SET retrieved_decision_ids_json = {lists} "
        f"WHERE decision_id = {decision_id}",
        "UPDATE audit_entries SET retrieved_decision_ids_json = "
        f"json_set(retrieved_decision_ids_json, '$.{name}', {lists}) "
        f"WHERE decision_id = {decision_id}",
    )
    issues = check_store(store_copy, CONFIG)
    assert (IssueKind.EVIDENCE, decision_id) in {(i.kind, i.decision_id) for i in issues}, issues


def test_evidence_from_another_run_is_reported(path: Path) -> None:
    other = EpisodicMemory.open(path, dataclasses.replace(CONFIG, run_id="other"))
    attempts = calibration_attempts()[:1]
    fill(other, attempts)
    fill(EpisodicMemory.open(path, CONFIG), attempts * 2)
    assert check_store(path, CONFIG) == ()
    execute(path, "UPDATE decisions SET retrieved_decision_ids_json = '[1]' WHERE decision_id = 3")
    assert IssueKind.EVIDENCE in {issue.kind for issue in check_store(path, CONFIG)}


def test_a_dangling_foreign_key_is_a_database_issue(store_copy: Path) -> None:
    execute(
        store_copy,
        "INSERT INTO graph_edges (source_node_id, relation, target_node_id, decision_id, "
        "created_at) VALUES ('ObjectType:Cube', 'X', 'ObjectType:Cube', 999, 'now')",
    )
    assert IssueKind.DATABASE in {issue.kind for issue in check_store(store_copy, CONFIG)}
