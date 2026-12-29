"""Checklist 6.3, frozen track: evidence comes from a shared, read-only store and nowhere else."""

import dataclasses
import itertools
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from memory_helpers import (
    MEMORY_VARIANTS,
    Attempt,
    file_hashes,
    fill,
    lift_candidate,
    lift_candidates,
    lift_context,
    make_config,
    make_outcome,
    make_trajectory,
    random_attempts,
    reference_evidence,
    rows,
    sole,
    table_contents,
)

from episodic_memory import (
    EpisodicMemory,
    SchemaMismatchError,
    StaleRankingError,
    StorageError,
)
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.storage.sqlite_store import IssueKind, SqliteStore, check_store

QUERY = lift_context("glossy", rel_x=0.05)


class Shared(NamedTuple):
    """A store with the listed runs `one` and `two`, and the runs `between` and `after`."""

    path: Path
    listed: dict[int, Attempt]
    unlisted: dict[int, Attempt]


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Shared:
    path = tmp_path_factory.mktemp("shared") / "frozen.sqlite"
    found: dict[str, dict[int, Attempt]] = {}
    for seed, run in enumerate(("one", "between", "two", "after")):
        attempts = random_attempts(seed, 40)
        memory = EpisodicMemory.open(path, make_config("base", run_id=run, seed=seed))
        found[run] = dict(zip(fill(memory, attempts), attempts, strict=True))
    return Shared(path, found["one"] | found["two"], found["between"] | found["after"])


@pytest.fixture
def shared(template: Shared, tmp_path: Path) -> Shared:
    target = tmp_path / "shared"
    shutil.copytree(template.path.parent, target)
    return template._replace(path=target / template.path.name)


def open_frozen(path: Path, variant: str = "graph", **changes: Any) -> SqliteStore:
    config = make_config(variant, run_id="evaluation", **changes)
    return SqliteStore(path, config, source_runs=("one", "two"))


def open_memory(
    directory: Path, shared: Shared, variant: str = "graph"
) -> tuple[EpisodicMemory, SqliteStore, SqliteStore]:
    config = make_config(variant, run_id="evaluation")
    own = SqliteStore(directory / "own.sqlite", config, memory_mode="frozen")
    frozen = SqliteStore(shared.path, config, source_runs=("one", "two"))
    return EpisodicMemory(own, config, evidence_store=frozen), own, frozen


def every_neighbor(store: SqliteStore) -> tuple[Any, ...]:
    query = FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(QUERY, lift_candidate("standard_0"))
    return store.search(query, limit=1000, cutoff=10**9)


# --- Read-only opening ----------------------------------------------------------------------------


def test_read_only_opening_changes_nothing(shared: Shared) -> None:
    before, tables = file_hashes(shared.path.parent), table_contents(shared.path)
    store = open_frozen(shared.path)
    neighbors = every_neighbor(store)
    ids = [neighbor.decision_id for neighbor in neighbors]
    store.lookup(
        FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(QUERY, lift_candidate("standard_0")),
        ids,
        cutoff=1000,
    )
    store.expand(ids[:8], cutoff=1000)
    store.latest_decision_id()
    assert file_hashes(shared.path.parent) == before  # while open, and no journal beside it
    store.close()
    assert file_hashes(shared.path.parent) == before
    assert table_contents(shared.path) == tables
    assert [run["run_id"] for run in tables["runs"]].count("evaluation") == 0


def test_a_read_only_store_refuses_to_write(shared: Shared, tmp_path: Path) -> None:
    before = file_hashes(shared.path.parent)
    config = make_config("graph", run_id="evaluation")
    store = SqliteStore(shared.path, config, source_runs=("one", "two"))
    memory = EpisodicMemory(store, config)
    ranked = memory.rerank(QUERY, lift_candidates())
    assert ranked.as_of_decision_id == max(shared.listed)
    with pytest.raises(StorageError):
        memory.record(ranked, make_outcome(), make_trajectory())
    with pytest.raises(StorageError):
        store.finish_run()
    assert file_hashes(shared.path.parent) == before


def test_only_listed_runs_are_visible(shared: Shared) -> None:
    assert min(shared.listed) < min(shared.unlisted) < max(shared.listed) < max(shared.unlisted)
    store = open_frozen(shared.path)
    assert store.latest_decision_id() == max(shared.listed)
    neighbors = every_neighbor(store)
    assert {neighbor.decision_id for neighbor in neighbors} == set(shared.listed)
    for neighbor in neighbors:
        outcome = shared.listed[neighbor.decision_id].outcome
        assert neighbor.succeeded == (outcome.label == "success")
        assert neighbor.return_value == outcome.return_value

    query = FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(QUERY, lift_candidate("standard_0"))
    both = [*shared.listed, *shared.unlisted]
    assert {n.decision_id for n in store.lookup(query, both, cutoff=1000)} == set(shared.listed)
    seed = min(shared.listed)
    reached = {path.decision_id for path in store.expand([seed], cutoff=1000)}
    assert reached == set(shared.listed) - {seed}  # every decision shares the Cube node

    one = SqliteStore(shared.path, make_config("graph", run_id="x"), source_runs=("one",))
    assert {n.decision_id for n in every_neighbor(one)} == set(range(1, 41))


def test_a_source_run_need_not_share_the_config(shared: Shared) -> None:
    stored = rows(shared.path, "SELECT config_hash FROM runs WHERE run_id = 'one'")
    config = make_config("graph", run_id="one")  # another variant under the same run ID
    assert config.config_hash != stored[0]["config_hash"]
    SqliteStore(shared.path, config, source_runs=("one",)).close()


def test_read_only_errors(shared: Shared, tmp_path: Path) -> None:
    before = file_hashes(shared.path.parent)
    missing = tmp_path / "empty"
    missing.mkdir()
    with pytest.raises(StorageError):
        open_frozen(missing / "none.sqlite")
    assert list(missing.iterdir()) == []  # opening must not create it
    with pytest.raises(StorageError):
        SqliteStore(shared.path, make_config("graph"), source_runs=("one", "three"))
    other = dataclasses.replace(LIFT_FEATURE_SCHEMA, version="lift-features-2")
    with pytest.raises(SchemaMismatchError):
        open_frozen(shared.path, feature_schema=other)
    (missing / "blank.sqlite").touch()
    with pytest.raises((StorageError, SchemaMismatchError)):
        open_frozen(missing / "blank.sqlite")
    assert (missing / "blank.sqlite").stat().st_size == 0  # no schema was written
    assert file_hashes(shared.path.parent) == before


# --- Reranking from the shared store --------------------------------------------------------------


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_evidence_is_the_frozen_store_at_every_step(
    variant: str, shared: Shared, tmp_path: Path
) -> None:
    memory, own, _ = open_memory(tmp_path, shared, variant)
    before = file_hashes(shared.path.parent)
    contexts = [lift_context(f, rel_x=0.01 * i) for i, f in enumerate(("matte", "glossy") * 5)]
    for step, context in enumerate(contexts):
        ranked = memory.rerank(context, lift_candidates())
        assert ranked.as_of_decision_id == step  # the run's own file, not the shared one
        for scored in ranked.candidates:
            expected = reference_evidence(shared.listed, context, scored.candidate, variant, 0.5)
            actual = scored.evidence.records
            assert [r.decision_id for r in actual] == [r.decision_id for r in expected]
            assert [r.weight for r in actual] == pytest.approx([r.weight for r in expected])
            for record in actual:
                # Own IDs start at 1 too, so only the content tells the two stores apart.
                outcome = shared.listed[record.decision_id].outcome
                assert record.succeeded == (outcome.label == "success")
                assert record.return_value == outcome.return_value
        # An own record at distance 0 of the next equal query, with a return no other record has.
        memory.record(ranked, make_outcome("missed_grasp", -0.2), make_trajectory())
        again = memory.rerank(context, lift_candidates())
        assert again.candidates == ranked.candidates
        assert again.selected_candidate_id == ranked.selected_candidate_id
    assert own.latest_decision_id() == len(contexts)
    assert file_hashes(shared.path.parent) == before


def test_record_still_detects_a_stale_ranking(shared: Shared, tmp_path: Path) -> None:
    memory, own, _ = open_memory(tmp_path, shared)
    stale = memory.rerank(QUERY, lift_candidates())
    memory.record(stale, make_outcome(), make_trajectory())
    with pytest.raises(StaleRankingError):
        memory.record(stale, make_outcome(), make_trajectory())
    assert own.latest_decision_id() == 1


def test_memory_mode_is_stored(shared: Shared, tmp_path: Path) -> None:
    open_memory(tmp_path, shared)
    EpisodicMemory.open(tmp_path / "online.sqlite", make_config())
    modes = [
        rows(tmp_path / f"{name}.sqlite", "SELECT memory_mode FROM runs")
        for name in ("own", "online")
    ]
    assert modes == [[{"memory_mode": "frozen"}], [{"memory_mode": "online"}]]


# --- Consistency ----------------------------------------------------------------------------------


def test_check_store_resolves_evidence_in_the_named_records(shared: Shared, tmp_path: Path) -> None:
    memory, own, _ = open_memory(tmp_path, shared)
    for _ in range(5):
        ranked = memory.rerank(QUERY, lift_candidates())
        memory.record(ranked, make_outcome(), make_trajectory())
    path, config = tmp_path / "own.sqlite", make_config("graph", run_id="evaluation")
    assert check_store(path, config, evidence_ids=shared.listed) == ()

    # Without the list, the evidence must be earlier records of the run, which it is not.
    issues = check_store(path, config)
    assert {issue.kind for issue in issues} == {IssueKind.EVIDENCE}
    assert [issue.decision_id for issue in issues] == [1, 2, 3, 4, 5]
    used = {
        record.decision_id for scored in ranked.candidates for record in scored.evidence.records
    }
    for absent in (min(used), max(used)):
        issues = check_store(path, config, evidence_ids=set(shared.listed) - {absent})
        assert {issue.kind for issue in issues} == {IssueKind.EVIDENCE}, absent
    assert len(check_store(path, config, evidence_ids=())) == 5
    own.close()


def test_the_runs_own_ids_do_not_excuse_missing_evidence(tmp_path: Path) -> None:
    """Both files count from 1. An ID must be in the named records, not merely in the run."""
    path, config = tmp_path / "run.sqlite", make_config("vector")
    memory = EpisodicMemory.open(path, config)
    standard = lift_candidate("standard_0")
    fill(memory, [Attempt(QUERY, standard, make_outcome())] * 3)
    assert check_store(path, config) == ()
    issues = check_store(path, config, evidence_ids=[1])  # decision 3 also used 2
    assert [(issue.kind, issue.decision_id) for issue in issues] == [(IssueKind.EVIDENCE, 3)]


# --- Closing --------------------------------------------------------------------------------------


def test_finish_run_and_close(tmp_path: Path) -> None:
    path, config = tmp_path / "run.sqlite", make_config()
    store = SqliteStore(path, config)
    memory = EpisodicMemory(store, config)
    memory.record(
        memory.rerank(QUERY, sole(lift_candidate("standard_0"))), make_outcome(), make_trajectory()
    )
    columns = "SELECT status, started_at, finished_at FROM runs"
    assert rows(path, columns)[0]["finished_at"] is None
    before = table_contents(path)
    store.finish_run()
    store.close()
    store.close()
    (run,) = rows(path, columns)
    assert run["status"] == "finished"
    started, finished = (datetime.fromisoformat(run[k]) for k in ("started_at", "finished_at"))
    assert finished.tzinfo is not None and finished >= started
    after = table_contents(path)
    changed = {
        key
        for old, new in zip(before["runs"], after["runs"], strict=True)
        for key in old
        if old[key] != new[key]
    }
    assert changed == {"status", "finished_at"}
    assert {k: v for k, v in after.items() if k != "runs"} == {
        k: v for k, v in before.items() if k != "runs"
    }
    assert check_store(path, config) == ()


def test_finish_run_touches_only_its_own_run(tmp_path: Path) -> None:
    path = tmp_path / "runs.sqlite"
    stores = [SqliteStore(path, make_config(run_id=run)) for run in ("a", "b")]
    stores[0].finish_run()
    status = {row["run_id"]: row["status"] for row in rows(path, "SELECT * FROM runs")}
    assert status == {"a": "finished", "b": "running"}
    for store in itertools.chain(stores, stores):
        store.close()


# --- Files that macOS adds ------------------------------------------------------------------------


def beside_the_trajectories(shared: Shared, name: str) -> tuple[IssueKind, ...]:
    """What the check reports after a file was added. Without it, the store has no issues."""
    config = make_config("base", run_id="one", seed=0)
    assert check_store(shared.path, config) == ()
    directory = shared.path.with_name(f"{shared.path.name}_trajectories")
    assert not (directory / name).exists()
    (directory / name).write_bytes(b"x")
    return tuple(issue.kind for issue in check_store(shared.path, config))


@pytest.mark.parametrize("name", [".DS_Store", "._.DS_Store", "._00000001.npz", "._notes"])
def test_files_that_macos_adds_are_no_issue(name: str, shared: Shared) -> None:
    assert beside_the_trajectories(shared, name) == ()


@pytest.mark.parametrize(
    "name",
    [
        "notes.txt",
        "DS_Store",
        ".DS_Store.npz",
        ".DS_Store2",
        ".hidden",
        ".localized",
        "_.npz",
        "00009999.npz",
        ".00009999.npz.tmp",  # left by an interrupted write of the store
    ],
)
def test_every_other_unknown_file_is_reported(name: str, shared: Shared) -> None:
    assert beside_the_trajectories(shared, name) == (IssueKind.ORPHAN_FILE,)
