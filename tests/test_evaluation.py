"""Checklist 6.2 and 6.3: the evaluation runner, its exports, and everything it must refuse."""

import contextlib
import dataclasses
import fcntl
import io
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
from eval_helpers import (
    CONFIG,
    EXPORTS,
    FINAL_SEEDS,
    FROZEN_LABEL,
    MEMORY,
    RUNS,
    commit_all,
    config_content,
    copy_repository,
    fake_lift,
    freeze,
    git,
    make_repository,
    pose_dependent,
    prepare_repository,
    read_csv,
    reference_metrics,
    reference_score,
    rehash,
    same_finish_everywhere,
    sha256,
    stored_attempts,
    typed,
    without_history,
    write_config,
    write_csv,
)
from lift_helpers import FAMILIES, GRASPS, SEED, FakeLift
from memory_helpers import Attempt, execute, rows

from episodic_memory import MemoryConfig, StorageError, ValidationError
from episodic_memory.adapters.lift.memory_schema import to_core_candidates
from episodic_memory.adapters.lift.outcome import OutcomeLabel
from episodic_memory.adapters.lift.regimes import LiftSetup, load_lift_setup
from episodic_memory.evaluation import report, runner
from episodic_memory.evaluation.export import audit_problem
from episodic_memory.evaluation.metrics import AttemptRow, RunRow, TimingRow, run_metrics
from episodic_memory.evaluation.runner import (
    RefusedError,
    require_final_ready,
    run_identity,
    run_seeds,
    verify_runs,
)
from episodic_memory.evaluation.settings import (
    EvalSettings,
    condition_config,
    frozen_source_runs,
    load_settings,
)
from episodic_memory.storage.sqlite_store import SqliteStore, check_store

CORE = to_core_candidates(GRASPS)
FINAL = Path("artifacts/m6/final")
REHEARSAL = Path("artifacts/m6/rehearsal")
STORE = Path("artifacts/m6/frozen_store/frozen.sqlite")
DETERMINISTIC = ("attempts.csv", "overrides.csv", "calibration.csv")
PER_BLOCK = 3


class World(NamedTuple):
    """Two full fake seeds in a temporary repository, which is the working directory."""

    root: Path
    final: Path
    settings: EvalSettings
    setup: LiftSetup
    calls: Counter[str]
    most_open: int
    left_open: int

    def database(self, seed: int, track: str, name: str) -> Path:
        return self.final / f"seed-{seed}" / "db" / f"{track}-{name}.sqlite"

    def config(self, seed: int, track: str, name: str) -> MemoryConfig:
        condition = next(c for c in self.settings.conditions if c.name == name)
        track_name: Any = track
        return condition_config(
            condition, track_name, seed, self.setup, self.settings, mode="final"
        )

    def exports(self, name: str, seed: int = SEED) -> list[dict[str, str]]:
        return read_csv(self.final / f"seed-{seed}" / name)


class OpenStores:
    """Counts the stores that are open at the same time."""

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        self.now: set[int] = set()
        self.most = 0
        start, close = SqliteStore.__init__, SqliteStore.close

        def counted_start(store: SqliteStore, *args: Any, **kwargs: Any) -> None:
            start(store, *args, **kwargs)
            self.kept.append(store)  # so that no ID is reused
            self.now.add(id(store))
            self.most = max(self.most, len(self.now))

        def counted_close(store: SqliteStore) -> None:
            close(store)
            self.now.discard(id(store))

        self.kept: list[SqliteStore] = []
        patch.setattr(SqliteStore, "__init__", counted_start)
        patch.setattr(SqliteStore, "close", counted_close)


@pytest.fixture(scope="module")
def built_world(tmp_path_factory: pytest.TempPathFactory) -> World:
    root = tmp_path_factory.mktemp("world") / "repo"
    with pytest.MonkeyPatch.context() as patch:
        with fake_lift(pose_dependent) as fake:
            prepare_repository(root)
            patch.chdir(root)
            fake.clear()
            settings = load_settings(CONFIG)
            setup = load_lift_setup(settings.regimes)
            with pytest.MonkeyPatch.context() as counting:
                stores = OpenStores(counting)
                run_seeds(root, root / FINAL, FINAL_SEEDS, settings, setup, mode="final")
            calls = Counter(fake.names)
            assert all(env.closed == 1 for env in fake.envs)
        most, left = stores.most, len(stores.now)
        return World(root, root / FINAL, settings, setup, calls, most, left)


@pytest.fixture
def world(built_world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    monkeypatch.chdir(built_world.root)
    return built_world


# --- One seed -------------------------------------------------------------------------------------


def test_every_run_exists_and_calibration_is_simulated_once(world: World) -> None:
    # Per seed: one calibration of 64 and 14 runs of 12 attempts.
    assert world.calls["make_env"] == 2 * (1 + 14)
    assert world.calls["execute"] == 2 * (64 + 14 * 12)
    assert (world.most_open, world.left_open) == (2, 0)
    assert sorted(p.name for p in world.final.iterdir() if not p.name.startswith(".")) == [
        "run.json",
        "seed-1060",
        "seed-1061",
    ]
    for seed in FINAL_SEEDS:
        directory = world.final / f"seed-{seed}"
        assert {p.name for p in directory.iterdir()} == {*EXPORTS, "seed.json", "db"}
        names = {p.name for p in (directory / "db").iterdir() if p.is_file()}
        assert names == {f"{track}-{name}.sqlite" for track, name in RUNS}


def test_every_database_holds_its_condition(world: World) -> None:
    frozen_ids = range(1, 65)
    for seed in FINAL_SEEDS:
        for track, name in RUNS:
            path, config = world.database(seed, track, name), world.config(seed, track, name)
            (run,) = rows(path, "SELECT * FROM runs")
            assert run["run_id"] == f"{config.experiment_id}/{track}/{name}/seed-{seed}"
            assert run["config_hash"] == config.config_hash
            assert (run["status"], run["memory_mode"]) == ("finished", track)
            assert run["finished_at"] is not None
            phases = Counter(row["phase"] for row in rows(path, "SELECT phase FROM decisions"))
            calibrated = track == "online" and name != "no_calibration"
            assert phases == ({"calibration": 64} if calibrated else {}) | {"online": 12}
            evidence = frozen_ids if track == "frozen" else None
            assert check_store(path, config, evidence_ids=evidence) == (), (track, name)


def transformed(name: str) -> Callable[[Attempt], Attempt]:
    if name == "no_finish":
        return same_finish_everywhere
    return without_history if name == "no_recent_history" else lambda attempt: attempt


@pytest.mark.parametrize(("track", "name"), RUNS)
def test_every_score_follows_from_the_condition(track: str, name: str, world: World) -> None:
    """Evidence and scores of all 12 candidates, recomputed without the library.

    This is what proves the wiring: the right store, feature weights, outcomes and critic mode.
    """
    if name in ("base", "finish_rule"):
        variant = name
    else:
        variant = name if name in MEMORY else "graph"
    change = transformed(name)
    path = world.database(SEED, track, name)
    own = {i: change(a) for i, a in stored_attempts(path).items()}
    shared = {i: change(a) for i, a in stored_attempts(world.root / STORE).items()}
    first_online = len(own) - 12 + 1
    for decision_id in (first_online, first_online + 4, first_online + 11):
        if track == "frozen":
            earlier = shared
        else:
            earlier = {i: a for i, a in own.items() if i < decision_id}
        donors = None
        if name == "shuffled_memory":
            count = decision_id - 1
            order = np.random.default_rng([SEED, 20, count]).permutation(count)
            donors = {i + 1: int(k) + 1 for i, k in enumerate(order)}
        (audit,) = rows(path, f"SELECT * FROM audit_entries WHERE decision_id = {decision_id}")
        entries = {
            entry["candidate_id"]: entry
            for entry in json.loads(audit["candidate_scores_json"])["candidates"]
        }
        assert len(entries) == 12
        for candidate in CORE:
            entry = entries[candidate.candidate_id]
            if variant in ("base", "finish_rule"):
                assert (entry["evidence"], entry["final_score"]) == ([], candidate.base_score)
                continue
            mode = {"critic_return_only": "return_only", "critic_risk_only": "risk_only"}
            expected = reference_score(
                earlier,
                own[decision_id].context,
                candidate,
                variant,
                donors=donors,
                mode=mode.get(name, "combined"),
            )
            assert [r["decision_id"] for r in entry["evidence"]] == expected["ids"]
            for key in ("support", "remembered_return", "failure_risk", "final_score"):
                assert entry[key] == pytest.approx(expected[key], abs=1e-9), (candidate, key)


def test_the_history_of_each_track(world: World) -> None:
    for track, name in RUNS:
        table = rows(world.database(SEED, track, name), "SELECT * FROM decisions")
        labels = [row["outcome"] for row in table]  # calibration first, where there is any
        for i, row in enumerate(table):
            recent = json.loads(row["context_json"])["recent_outcomes"]
            assert recent == labels[max(0, i - 5) : i], (track, name, i)


def test_run_and_seed_files(world: World) -> None:
    run = json.loads((world.final / "run.json").read_text())
    assert set(run) == set(
        "schema_version command mode commit versions config_sha256 preregistration_sha256 "
        "regimes_sha256 frozen_store_sha256 source_sha256 started_at".split()
    )
    assert run["mode"] == "final"
    assert run["config_sha256"] == sha256(world.root / CONFIG)
    assert run["regimes_sha256"] == sha256(world.root / "configs" / "regimes.toml")
    prereg = world.root / ".pipeline" / "preregistration.md"
    assert run["preregistration_sha256"] == sha256(prereg)
    assert run["frozen_store_sha256"] == sha256(world.root / STORE)
    for seed in FINAL_SEEDS:
        directory = world.final / f"seed-{seed}"
        content = json.loads((directory / "seed.json").read_text())
        assert content["seed"] == seed
        assert content["run_sha256"] == sha256(world.final / "run.json")
        begin, end = (datetime.fromisoformat(content[k]) for k in ("started_at", "finished_at"))
        trajectories = (world.root / STORE).with_name(f"{STORE.name}_trajectories")
        size = sum(p.stat().st_size for p in (world.root / STORE, *trajectories.iterdir()))
        assert content["frozen_store_bytes"] == size  # counted like storage_bytes
        assert begin.utcoffset() == end.utcoffset() == timedelta(0)
        assert datetime.fromisoformat(run["started_at"]) <= begin < end
        assert content["files"] == {name: sha256(directory / name) for name in EXPORTS}
        found = {Path(name).name: digest for name, digest in content["databases"].items()}
        databases = sorted((directory / "db").glob("*.sqlite"))
        assert found == {p.name: sha256(p) for p in databases}
        assert json.dumps(content).count(run["frozen_store_sha256"]) == 2  # before and after


# --- Exports --------------------------------------------------------------------------------------


def test_export_files_have_the_declared_rows(world: World) -> None:
    for seed in FINAL_SEEDS:
        directory = world.final / f"seed-{seed}"
        for name, columns in EXPORTS.items():
            text = (directory / name).read_bytes().decode()
            assert text.splitlines()[0] == ",".join(columns), name
            assert "\r" not in text and text.endswith("\n")
        attempts = world.exports("attempts.csv", seed)
        keys = [(row["track"], row["condition"], int(row["index"])) for row in attempts]
        assert keys == [(track, name, i) for track, name in RUNS for i in range(12)]
        assert [int(row["block_index"]) for row in attempts[:12]] == [1] * 3 + [2] * 3 + [3] * 3 + [
            4
        ] * 3
        assert {row["seed"] for row in attempts} == {str(seed)}
        runs = world.exports("runs.csv", seed)
        assert [(row["track"], row["condition"]) for row in runs] == list(RUNS)
        timings = world.exports("timings.csv", seed)
        assert len(timings) == 14 * 12
        assert all(float(row["latency_ms"]) > 0 and float(row["write_ms"]) > 0 for row in timings)
        calibration = world.exports("calibration.csv", seed)
        assert [int(row["index"]) for row in calibration] == list(range(64))
        cells = Counter((row["finish"], row["candidate_family"]) for row in calibration)
        assert cells == {(f, family): 8 for f in ("matte", "glossy") for family in FAMILIES}


def test_attempts_are_paired_across_conditions(world: World) -> None:
    for seed in FINAL_SEEDS:
        keys: dict[int, set[str]] = {}
        for row in world.exports("attempts.csv", seed):
            keys.setdefault(int(row["index"]), set()).add(row["condition_key"])
        assert all(len(found) == 1 for found in keys.values())
        values = [found.pop() for found in keys.values()]
        assert len(set(values)) == 12
        assert all(re.fullmatch("[0-9a-f]{16}", value) for value in values)


def recomputed(
    path: Path, row: Mapping[str, Any], shared: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """The evidence columns of one attempt, from the database and the M6 specification."""
    own = [
        other
        for other in rows(path, "SELECT * FROM decisions")
        if other["decision_id"] < row["decision_id"]
    ]
    source = own if shared is None else shared
    history = own if shared is None else own + shared
    (audit,) = rows(path, f"SELECT * FROM audit_entries WHERE decision_id = {row['decision_id']}")
    scores = json.loads(audit["candidate_scores_json"])
    total: Counter[Any] = Counter()
    for entry in scores["candidates"]:
        used = {record["decision_id"] for record in entry["evidence"]}
        relevant = {
            other["decision_id"]: other["outcome"] == "success"
            for other in source
            if other["finish"] == row["finish"]
            and other["candidate_family"] == entry["action_family"]
        }
        successes = {i for i, ok in relevant.items() if ok}
        failures = set(relevant) - successes
        weights = {hops: 0.0 for hops in (0, 2)}
        for record in entry["evidence"]:
            weights[record["hops"]] += record["weight"]
        filled = {r["decision_id"] for r in entry["evidence"] if r["hops"]}
        total.update(
            {
                "evidence_n": len(used),
                "relevant_n": len(used & set(relevant)),
                "failure_hits": len(used & failures),
                "failure_possible": min(len(failures), 16),
                "success_hits": len(used & successes),
                "success_possible": min(len(successes), 16),
                "capped_candidates": int(sum(weights.values()) >= 8 - 1e-9),
                "filled_n": len(filled),
                "filled_failures": sum(
                    other["outcome"] != "success"
                    for other in source
                    if other["decision_id"] in filled
                ),
            }
        )
        total["evidence_count"] += len(used) / 12
        total["evidence_weight"] += sum(weights.values()) / 12
        total["retrieved_weight"] += weights[0] / 12
        total["filled_weight"] += weights[2] / 12
    with np.load(path.parent / row["trajectory_path"]) as trajectory:
        steps = len(trajectory["cube_height_m"])
    return dict(total) | {
        "block_index": row["block_index"],
        "finish": row["finish"],
        "candidate_id": row["candidate_id"],
        "candidate_family": row["candidate_family"],
        "selector_source": row["selector_source"],
        "override": row["override"],
        "outcome": row["outcome"],
        "return_value": row["return_value"],
        "steps": steps,
        "glossy_slip_before": sum(
            other["finish"] == "glossy" and other["outcome"] == "slip_during_lift"
            for other in history
        ),
        "winner_candidate_id": scores["critic"]["winner_candidate_id"] or "",
        "fallback_reason": audit["fallback_reason"] or "",
        "support": audit["support"],
        "margin": audit["margin"],
        "audit_ok": 1,
    }


@pytest.mark.parametrize(
    ("track", "name"), [run for run in RUNS if run[1] not in ("base", "finish_rule")]
)
def test_attempt_columns_equal_the_database(track: str, name: str, world: World) -> None:
    path = world.database(SEED, track, name)
    shared = rows(world.root / STORE, "SELECT * FROM decisions") if track == "frozen" else None
    table = [
        row
        for row in world.exports("attempts.csv")
        if (row["track"], row["condition"]) == (track, name)
    ]
    online = rows(path, "SELECT * FROM decisions WHERE phase = 'online' ORDER BY decision_id")
    for exported, row in zip(table, online, strict=True):
        expected = recomputed(path, row, shared)
        for column, value in expected.items():
            if isinstance(value, str):
                assert exported[column] == value, column
            else:
                assert float(exported[column]) == pytest.approx(value, abs=1e-9), column


def test_filled_failures_are_true_outcomes_also_when_shuffled(world: World) -> None:
    path = world.database(SEED, "online", "shuffled_memory")
    failed = {
        row["decision_id"]: row["outcome"] != "success"
        for row in rows(path, "SELECT * FROM decisions")
    }
    true, donated = [], []
    for decision_id in range(65, 77):
        (audit,) = rows(path, f"SELECT * FROM audit_entries WHERE decision_id = {decision_id}")
        count = decision_id - 1
        order = np.random.default_rng([SEED, 20, count]).permutation(count)
        filled = [
            record["decision_id"]
            for entry in json.loads(audit["candidate_scores_json"])["candidates"]
            for record in entry["evidence"]
            if record["hops"]
        ]
        true.append(sum(failed[i] for i in filled))
        donated.append(sum(failed[int(order[i - 1]) + 1] for i in filled))
    exported = [
        int(row["filled_failures"])
        for row in world.exports("attempts.csv")
        if row["condition"] == "shuffled_memory"
    ]
    assert exported == true
    assert true != donated  # so the two readings can be told apart here


def test_equal_evidence_sets_have_equal_keys(world: World) -> None:
    keys: dict[str, str] = {}
    for track, name in RUNS:
        exported = [
            row["evidence_key"]
            for row in world.exports("attempts.csv")
            if (row["track"], row["condition"]) == (track, name)
        ]
        audits = rows(
            world.database(SEED, track, name),
            "SELECT * FROM audit_entries ORDER BY decision_id DESC LIMIT 12",
        )[::-1]
        for key, audit in zip(exported, audits, strict=True):
            sets = {
                entry["candidate_id"]: sorted(r["decision_id"] for r in entry["evidence"])
                for entry in json.loads(audit["candidate_scores_json"])["candidates"]
            }
            assert re.fullmatch("[0-9a-f]{16}", key)
            assert keys.setdefault(json.dumps(sets, sort_keys=True), key) == key
    assert len(set(keys.values())) == len(keys) > 12


def test_every_override_is_exported_and_judged_against_base(world: World) -> None:
    effects: Counter[str] = Counter()
    for seed in FINAL_SEEDS:
        attempts = world.exports("attempts.csv", seed)
        by_key = {(row["track"], row["condition"], row["index"]): row for row in attempts}
        overrides = world.exports("overrides.csv", seed)
        keys = [(row["track"], row["condition"], row["index"]) for row in overrides]
        assert keys == [key for key, row in by_key.items() if row["override"] == "1"]
        for key, row in zip(keys, overrides, strict=True):
            attempt, base = by_key[key], by_key["online", "base", row["index"]]
            assert (row["outcome"], row["base_outcome"]) == (attempt["outcome"], base["outcome"])
            ok, base_ok = (row[k] == "success" for k in ("outcome", "base_outcome"))
            effect = "neutral" if ok == base_ok else "correct" if ok else "harmful"
            assert row["effect"] == effect
            effects[f"{effect} {ok}"] += 1
            assert row["base_candidate_id"] == base["candidate_id"] == "standard_0"
            assert row["selected_candidate_id"] == attempt["candidate_id"] != "standard_0"
            gain = float(row["selected_final"]) - float(row["base_final"])
            assert gain == pytest.approx(float(row["margin"]), abs=1e-9)
            assert gain >= 0.08 - 1e-9
            assert min(float(row["base_support"]), float(row["selected_support"])) >= 3 - 1e-9
            if row["condition"] == "graph":
                score = 0.7 * float(row["selected_return"]) - 0.9 * float(row["selected_risk"])
                proposed = next(c for c in CORE if c.candidate_id == row["selected_candidate_id"])
                assert proposed.base_score + score == pytest.approx(float(row["selected_final"]))
            path = world.database(seed, row["track"], row["condition"])
            (audit,) = rows(
                path, f"SELECT * FROM audit_entries WHERE decision_id = {row['decision_id']}"
            )
            entries = {
                entry["candidate_id"]: entry
                for entry in json.loads(audit["candidate_scores_json"])["candidates"]
            }
            for side in ("base", "selected"):
                entry = entries[row[f"{side}_candidate_id"]]
                ids = json.loads(row[f"{side}_evidence_ids"])
                assert sorted(ids) == sorted(r["decision_id"] for r in entry["evidence"])
                assert float(row[f"{side}_risk"]) == pytest.approx(entry["failure_risk"])
            paths = json.loads(audit["graph_paths_json"])[row["selected_candidate_id"]]
            assert json.loads(row["graph_relations"]) == Counter(p["relation"] for p in paths)
            for name in ("base_candidate_id", "selected_candidate_id"):
                assert row[name] in row["explanation"]
    # The fake makes every kind occur, so none of the branches above is vacuous.
    assert set(effects) == {"correct True", "harmful False", "neutral True", "neutral False"}


def explained(text: str, candidate_id: str, other_id: str) -> dict[str, str]:
    """What the sentence says about one candidate: the text from its ID to the other one's."""
    part = text.split(candidate_id, 1)[1].split(other_id)[0]
    patterns = {
        "final": r"score (-?\d+\.\d+)",
        "support": r"support (\d+\.\d+)",
        "risk": r"failure fraction (\d+\.\d+)",
        "retrieved": r"(\d+) retrieved",
        "filled": r"(\d+) filled",
    }
    found = {name: re.search(pattern, part) for name, pattern in patterns.items()}
    assert all(found.values()), part
    return {name: match[1] for name, match in found.items() if match}


def test_explanations_state_the_numbers_of_their_row(world: World) -> None:
    checked = 0
    for seed in FINAL_SEEDS:
        for row in world.exports("overrides.csv", seed):
            path = world.database(seed, row["track"], row["condition"])
            where = f"WHERE decision_id = {row['decision_id']}"
            (audit,) = rows(path, f"SELECT candidate_scores_json FROM audit_entries {where}")
            entries = {
                entry["candidate_id"]: entry["evidence"]
                for entry in json.loads(audit["candidate_scores_json"])["candidates"]
            }
            ids = {side: row[f"{side}_candidate_id"] for side in ("base", "selected")}
            for side, other in (("base", "selected"), ("selected", "base")):
                stated = explained(row["explanation"], ids[side], ids[other])
                for name in ("final", "support", "risk"):
                    # The column rounded to as many decimals as the sentence shows.
                    decimals = len(stated[name].partition(".")[2])
                    assert decimals >= 2
                    error = 0.5 * 10**-decimals + 1e-12
                    column = float(row[f"{side}_{name}"])
                    assert float(stated[name]) == pytest.approx(column, abs=error), (side, name)
                    # The report quotes the sentence, and prints no other value than 0 as 0.
                    assert (float(stated[name]) == 0) == (column == 0), (side, name, column)
                counts = int(stated["retrieved"]), int(stated["filled"])
                assert sum(counts) == len(json.loads(row[f"{side}_evidence_ids"]))
                filled = sum(record["hops"] > 0 for record in entries[ids[side]])
                assert counts[1] == filled
                checked += 1
    assert checked > 20


def test_metrics_of_real_exports_equal_the_reference(world: World) -> None:
    attempts = [typed(row) for row in world.exports("attempts.csv")]
    timings = [typed(row) for row in world.exports("timings.csv")]
    runs = [typed(row) for row in world.exports("runs.csv")]
    base = [row for row in attempts if row["condition"] == "base"]
    for run in runs:
        key = (run["track"], run["condition"])
        mine = [row for row in attempts if (row["track"], row["condition"]) == key]
        clock = [row for row in timings if (row["track"], row["condition"]) == key]
        actual = run_metrics(
            [AttemptRow(**row) for row in mine],
            [AttemptRow(**row) for row in base],
            [TimingRow(**row) for row in clock],
            RunRow(**run),
        )
        expected = reference_metrics(mine, base, clock, run)
        for name, value in expected.items():
            assert actual[name] == (None if value is None else pytest.approx(value)), (key, name)
        assert (run["issues"], actual["audit_completeness"]) == (0, 1.0)
        assert run["decisions"] == run["audits_ok"]


# --- Verification ---------------------------------------------------------------------------------


def verify(
    world: World, directory: Path, seeds: tuple[int, ...] = FINAL_SEEDS, *, databases: bool = False
) -> list[str]:
    return verify_runs(directory, seeds, world.settings, world.setup, databases=databases)


@pytest.fixture
def copy(world: World, tmp_path: Path) -> Path:
    """The exports without the databases."""
    target = tmp_path / "final"
    shutil.copytree(world.final, target, ignore=shutil.ignore_patterns("db", "*.lock"))
    return target


def change_rows(
    seed_directory: Path,
    name: str,
    change: Callable[[dict[str, str]], dict[str, str] | None],
    *,
    keep_hash: bool = False,
) -> None:
    table = [changed for row in read_csv(seed_directory / name) if (changed := change(row))]
    write_csv(seed_directory / name, EXPORTS[name], table)
    if not keep_hash:
        rehash(seed_directory, name)


def is_graph(row: Mapping[str, str]) -> bool:
    return (row["track"], row["condition"]) == ("online", "graph")


def test_verification_passes_unchanged_runs(world: World, copy: Path) -> None:
    assert verify(world, world.final, databases=True) == []
    assert verify(world, copy) == []


def test_verification_detects_missing_runs_and_seeds(world: World, copy: Path) -> None:
    (copy / "seed-1061").rename(copy / "elsewhere")
    assert verify(world, copy)
    assert verify(world, copy, (SEED,)) == []
    for name in ("attempts.csv", "timings.csv", "runs.csv"):
        change_rows(copy / "seed-1060", name, lambda row: None if is_graph(row) else row)
    change_rows(copy / "seed-1060", "overrides.csv", lambda row: None if is_graph(row) else row)
    assert verify(world, copy, (SEED,))


def last_graph_row(row: dict[str, str]) -> bool:
    return is_graph(row) and row["index"] == "11"


@pytest.mark.parametrize(
    ("name", "change", "keep_hash"),
    [
        pytest.param(
            "attempts.csv",
            lambda row: row | {"steps": "5"} if last_graph_row(row) else row,
            True,
            id="changed export",
        ),
        pytest.param(
            "attempts.csv", lambda row: None if last_graph_row(row) else row, False, id="79 of 80"
        ),
        pytest.param(
            "attempts.csv",
            lambda row: row | {"condition_key": "0" * 16} if last_graph_row(row) else row,
            False,
            id="mismatched pair",
        ),
        pytest.param(
            "runs.csv",
            lambda row: row | {"config_hash": "0" * 64} if is_graph(row) else row,
            False,
            id="another config",
        ),
    ],
)
def test_verification_detects_changed_exports(
    name: str,
    change: Callable[[dict[str, str]], dict[str, str] | None],
    keep_hash: bool,
    world: World,
    copy: Path,
) -> None:
    change_rows(copy / "seed-1060", name, change, keep_hash=keep_hash)
    problems = verify(world, copy)
    assert problems
    assert all("1061" not in line for line in problems), problems  # the untouched seed is fine


def test_verification_detects_settings_other_than_the_recorded_ones(
    world: World, copy: Path
) -> None:
    changed = dataclasses.replace(world.settings, bandwidth=1.0)
    assert verify_runs(copy, FINAL_SEEDS, changed, world.setup, databases=False)


def test_verification_rebuilds_the_exports_from_the_databases(world: World, tmp_path: Path) -> None:
    target = tmp_path / "final"
    target.mkdir()
    shutil.copyfile(world.final / "run.json", target / "run.json")
    shutil.copytree(world.final / "seed-1060", target / "seed-1060")
    # A result edited in the export, with a matching hash, still contradicts the database.
    good = (target / "seed-1060" / "attempts.csv").read_bytes()
    change_rows(
        target / "seed-1060",
        "attempts.csv",
        lambda row: row | {"return_value": "0.5"} if last_graph_row(row) else row,
    )
    assert verify(world, target, (SEED,)) == []  # the exports alone cannot show it
    assert verify(world, target, (SEED,), databases=True)
    (target / "seed-1060" / "attempts.csv").write_bytes(good)
    rehash(target / "seed-1060", "attempts.csv")

    # The timestamp appears in no export, so only the hash can show this.
    execute(
        target / "seed-1060" / "db" / "frozen-flat.sqlite",
        "UPDATE decisions SET created_at = 'x' WHERE decision_id = 3",
    )
    assert verify(world, target, (SEED,)) == []
    assert verify(world, target, (SEED,), databases=True)


# --- Audit ----------------------------------------------------------------------------------------


class Audited(NamedTuple):
    decision: dict[str, Any]
    audit: dict[str, Any]
    outcomes: dict[int, tuple[bool, float]]
    config: MemoryConfig


def audited(world: World, name: str, where: str) -> Audited:
    path = world.database(SEED, "online", name)
    table = rows(path, "SELECT * FROM decisions")
    (audit,) = rows(path, f"SELECT * FROM audit_entries WHERE {where} LIMIT 1")
    return Audited(
        next(row for row in table if row["decision_id"] == audit["decision_id"]),
        audit,
        {row["decision_id"]: (row["outcome"] == "success", row["return_value"]) for row in table},
        world.config(SEED, "online", name),
    )


def problem(item: Audited, **changes: Any) -> str | None:
    changed = item._replace(**changes)
    return audit_problem(changed.decision, changed.audit, changed.outcomes, item.config, CORE)


def edited(item: Audited, change: Callable[[dict[str, Any]], None]) -> str | None:
    scores = json.loads(item.audit["candidate_scores_json"])
    change(scores)
    return problem(item, audit=item.audit | {"candidate_scores_json": json.dumps(scores)})


def test_an_override_audit_is_complete_and_every_change_is_found(world: World) -> None:
    item = audited(world, "graph", "override = 1")
    assert problem(item) is None
    assert problem(item, audit=None)

    for position in (0, 5, 11):
        for key in ("final_score", "support", "remembered_return", "failure_risk", "uncertainty"):

            def shift(scores: dict[str, Any], p: int = position, k: str = key) -> None:
                scores["candidates"][p][k] += 1e-6

            assert edited(item, shift), (position, key)

        def reweigh(scores: dict[str, Any], p: int = position) -> None:
            scores["candidates"][p]["evidence"][0]["weight"] *= 0.9

        assert edited(item, reweigh), position

        def drop(scores: dict[str, Any], p: int = position) -> None:
            del scores["candidates"][p]["evidence"][0]

        assert edited(item, drop), position

    for key, value in (
        ("winner_candidate_id", "standard_1"),
        ("selected_candidate_id", "standard_0"),
        ("fallback_reason", "low_margin"),
        ("margin", item.audit["margin"] + 1e-6),
        ("support", item.audit["support"] + 1e-6),
    ):

        def replace(scores: dict[str, Any], k: str = key, v: Any = value) -> None:
            scores["critic"][k] = v

        assert edited(item, replace), key

    # Rounding is not a problem.
    def nudge(scores: dict[str, Any]) -> None:
        scores["candidates"][0]["final_score"] += 1e-12

    assert edited(item, nudge) is None

    for key, value in (
        ("margin", item.audit["margin"] + 1e-6),
        ("support", item.audit["support"] + 1e-6),
        ("fallback_reason", "low_margin"),
        ("base_candidate_id", "standard_1"),
    ):
        assert problem(item, audit=item.audit | {key: value}), key

    # The scores must follow from the outcomes of the evidence, not only from each other.
    flipped = {i: (not ok, 0.98 if not ok else -0.12) for i, (ok, _) in item.outcomes.items()}
    assert problem(item, outcomes=flipped)


def test_a_fallback_audit_needs_its_reason(world: World) -> None:
    item = audited(world, "graph", "fallback_reason IS NOT NULL")
    assert problem(item) is None
    other = (
        "conflicting_evidence" if item.audit["fallback_reason"] == "low_support" else "low_support"
    )
    assert problem(item, audit=item.audit | {"fallback_reason": other})
    assert problem(item, audit=item.audit | {"fallback_reason": None})


def test_a_shuffled_audit_is_judged_by_the_donors(world: World) -> None:
    item = audited(world, "shuffled_memory", "decision_id = 76")
    order = np.random.default_rng([SEED, 20, 75]).permutation(75)
    donors = {i + 1: item.outcomes[int(k) + 1] for i, k in enumerate(order)}
    assert problem(item, outcomes=donors) is None
    assert problem(item)  # the true outcomes do not explain the scores


# --- The frozen store -----------------------------------------------------------------------------


def test_the_frozen_store_is_calibration_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_repository(tmp_path / "repo")
    seeds = {"frozen_store": [1060, 1061], "final": [1062]}
    write_config(root / CONFIG, config_content(seeds=seeds, frozen_store={"records": 128}))
    commit_all(root)
    monkeypatch.chdir(root)
    with fake_lift(pose_dependent) as fake:
        assert runner.main(["--config", str(CONFIG), "--build-frozen-store"]) == 0
        assert (fake.count("make_env"), fake.count("execute")) == (2, 128)
        settings = load_settings(CONFIG)
        runs = rows(root / STORE, "SELECT * FROM runs ORDER BY seed")
        assert tuple(run["run_id"] for run in runs) == frozen_source_runs(settings)
        assert [(run["seed"], run["variant"], run["status"]) for run in runs] == [
            (1060, "base", "finished"),
            (1061, "base", "finished"),
        ]
        table = rows(root / STORE, "SELECT * FROM decisions ORDER BY decision_id")
        assert [row["decision_id"] for row in table] == list(range(1, 129))
        assert [row["seed"] for row in table] == [1060] * 64 + [1061] * 64
        assert {row["selector_source"] for row in table} == {"calibration"}
        cells = Counter((row["finish"], row["candidate_family"]) for row in table)
        assert set(cells.values()) == {16} and len(cells) == 8

        # A second build would have other timestamps, so it must not replace the first.
        before = sha256(root / STORE)
        assert runner.main(["--config", str(CONFIG), "--build-frozen-store"]) != 0
        assert sha256(root / STORE) == before


def test_a_changed_frozen_store_stops_the_seed(world: World, tmp_path: Path) -> None:
    settings = dataclasses.replace(
        world.settings,
        frozen_store_sha256="0" * 64,
        conditions=tuple(c for c in world.settings.conditions if c.name in ("base", "graph")),
    )
    with (
        fake_lift(pose_dependent),
        pytest.raises((RefusedError, RuntimeError, StorageError, ValidationError)),
    ):
        run_seeds(world.root, tmp_path / "run", (SEED,), settings, world.setup, mode="final")
    assert not (tmp_path / "run" / "seed-1060").exists()


# --- Rehearsal, refusals and the state table ------------------------------------------------------


def command(*arguments: str) -> int:
    """The exit code of the runner, also when argparse refuses."""
    try:
        return runner.main(["--config", str(CONFIG), *arguments])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


@pytest.fixture(scope="module")
def rehearsed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A committed repository in which everything is ready for the final run of seed 1061."""
    root = tmp_path_factory.mktemp("ready") / "repo"
    with fake_lift(pose_dependent), pytest.MonkeyPatch.context() as patch:
        seeds = {"rehearsal": 1060, "final": [1061], "frozen_store": [FROZEN_LABEL]}
        prepare_repository(root, attempts_per_block=1, seeds=seeds)
        patch.chdir(root)
        assert command("--rehearsal") == 0
        assert command("--rehearsal", "--replica", "1") == 0
        # A copy, to save the time of a third run.
        shutil.copytree(root / REHEARSAL / "replica-1", root / REHEARSAL / "replica-2")
        assert command("--verify-rehearsal") == 0
    commit_all(root, "rehearsal")
    return root


@pytest.fixture
def ready(rehearsed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "ready"
    copy_repository(rehearsed, root, "db")
    monkeypatch.chdir(root)
    return root


def test_the_rehearsal_summary(rehearsed: Path) -> None:
    summary = json.loads((rehearsed / REHEARSAL / "summary.json").read_text())
    assert summary["passed"] is True
    identity = json.loads((rehearsed / REHEARSAL / "main" / "run.json").read_text())
    assert identity["mode"] == "rehearsal"
    for name in DETERMINISTIC:
        copies = {
            sha256(rehearsed / REHEARSAL / run / "seed-1060" / name)
            for run in ("main", "replica-1")
        }
        assert len(copies) == 1
    assert not (rehearsed / FINAL).exists()


def test_a_differing_or_absent_replica_fails_the_rehearsal(
    rehearsed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    shutil.copytree(rehearsed, root)
    monkeypatch.chdir(root)
    replica = root / REHEARSAL / "replica-2"
    replica.rename(root / "elsewhere")
    assert command("--verify-rehearsal") == 1
    assert json.loads((root / REHEARSAL / "summary.json").read_text())["passed"] is False
    (root / "elsewhere").rename(replica)
    # Every check of a single run is off, so only the comparison with the main run is left.
    monkeypatch.setattr(runner, "verify_runs", lambda *args, **kwargs: [])
    assert command("--verify-rehearsal") == 0
    for name, column in (
        ("attempts.csv", "steps"),
        ("overrides.csv", "uncertainty"),
        ("calibration.csv", "steps"),
    ):
        good = (replica / "seed-1060" / name).read_bytes()

        def change(row: dict[str, str], key: str = column) -> dict[str, str]:
            return row | {key: "5"}

        change_rows(replica / "seed-1060", name, change)
        assert command("--verify-rehearsal") == 1, name
        (replica / "seed-1060" / name).write_bytes(good)
        rehash(replica / "seed-1060", name)
    assert command("--verify-rehearsal") == 0


def test_copies_keep_every_git_object(tmp_path: Path) -> None:
    source = tmp_path / "source"
    for name in (".git/objects/db", "seed/db"):
        (source / name).mkdir(parents=True)
        (source / name / "file").write_text("x")
    copied = copy_repository(source, tmp_path / "copied", "db")
    assert [p.relative_to(copied).as_posix() for p in copied.rglob("file")] == [
        ".git/objects/db/file"
    ]


def test_a_ready_repository_is_accepted(ready: Path) -> None:
    require_final_ready(ready, load_settings(CONFIG))


@pytest.mark.parametrize(
    "changes",
    [
        {"bandwidth": None, "selection_sha256": None},
        {"bandwidth": 1.0},  # in the grid, but not what was selected
        {"selection_sha256": "0" * 64},
        {"frozen_store_sha256": None},
        {"frozen_store_sha256": "0" * 64},
    ],
    ids=lambda changes: "-".join(changes),
)
def test_final_needs_the_selected_values(changes: dict[str, Any], ready: Path) -> None:
    settings = dataclasses.replace(load_settings(CONFIG), **changes)
    with pytest.raises(RefusedError):
        require_final_ready(ready, settings)


def append(name: str) -> Callable[[Path], None]:
    def change(root: Path) -> None:
        with (root / name).open("a") as stream:
            stream.write("\n# changed\n")

    return change


def add_config(root: Path) -> None:
    (root / "configs" / "other.toml").write_text("x = 1\n")


def add_source(root: Path) -> None:
    (root / "src" / "new.py").write_text("NEW = 1\n")


def committed(change: Callable[[Path], None]) -> Callable[[Path], None]:
    def both(root: Path) -> None:
        change(root)
        commit_all(root)

    return both


def unfreeze(name: str) -> Callable[[Path], None]:
    def change(root: Path) -> None:
        manifest = root / ".pipeline" / "frozen.sha256"
        kept = [line for line in manifest.read_text().splitlines() if not line.endswith(name)]
        manifest.write_text("\n".join(kept) + "\n")

    return change


def freeze_without_commit(root: Path) -> None:
    unfreeze("preregistration.md")(root)
    commit_all(root)
    freeze(root, ".pipeline/preregistration.md")


def change_summary(**changes: Any) -> Callable[[Path], None]:
    def change(root: Path) -> None:
        path = root / REHEARSAL / "summary.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | changes, indent=1) + "\n")
        commit_all(root)

    return change


STORE_MANIFEST = STORE.with_name("manifest.json")


def change_manifest(**changes: Any) -> Callable[[Path], None]:
    """None removes a key: the manifest of a build that did not finish."""

    def change(root: Path) -> None:
        path = root / STORE_MANIFEST
        content = json.loads(path.read_text()) | changes
        kept = {key: value for key, value in content.items() if value is not None}
        path.write_text(json.dumps(kept, indent=1) + "\n")

    return change


def remove_summary(root: Path) -> None:
    (root / REHEARSAL / "summary.json").unlink()
    commit_all(root)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(append("artifacts/m6/bandwidth/selection.json"), id="selection file"),
        pytest.param(append(str(STORE)), id="store file"),
        pytest.param(append(str(CONFIG)), id="config"),
        pytest.param(append(".pipeline/preregistration.md"), id="preregistration"),
        pytest.param(append("configs/regimes.toml"), id="regimes"),
        pytest.param(append("src/library.py"), id="source"),
        pytest.param(append("src/schema.sql"), id="sql"),
        pytest.param(add_source, id="untracked source"),
        # In no identity hash, so only the comparison with HEAD can see it.
        pytest.param(add_config, id="untracked config"),
        pytest.param(append("pyproject.toml"), id="project file"),
        pytest.param(append("uv.lock"), id="lock file"),
        pytest.param(committed(append("src/library.py")), id="source after rehearsal"),
        pytest.param(committed(append("uv.lock")), id="pins after rehearsal"),
        pytest.param(
            committed(append(".pipeline/preregistration.md")), id="preregistration after freeze"
        ),
        pytest.param(committed(unfreeze("preregistration.md")), id="preregistration not frozen"),
        pytest.param(committed(unfreeze("eval_final.toml")), id="config not frozen"),
        pytest.param(committed(unfreeze("regimes.toml")), id="regimes not frozen"),
        pytest.param(freeze_without_commit, id="freeze not committed"),
        pytest.param(change_summary(passed=False), id="failed rehearsal"),
        pytest.param(remove_summary, id="no rehearsal"),
        pytest.param(change_manifest(records=63), id="store with 63 records"),
        pytest.param(change_manifest(sha256="0" * 64), id="store manifest with another hash"),
        pytest.param(change_manifest(records=None), id="store manifest without a count"),
        pytest.param(change_manifest(sha256=None), id="store manifest without a hash"),
        pytest.param(lambda root: (root / STORE_MANIFEST).unlink(), id="no store manifest"),
        pytest.param(lambda root: (root / STORE_MANIFEST).write_text("{"), id="broken manifest"),
    ],
)
def test_final_refuses_a_repository_that_is_not_ready(
    change: Callable[[Path], None], ready: Path
) -> None:
    settings = load_settings(CONFIG)
    change(ready)
    with pytest.raises(RefusedError):
        require_final_ready(ready, settings)
    assert command("--final") in (1, 3)
    assert not list((ready / FINAL).glob("seed-*"))


@pytest.mark.parametrize("seeds", ["1060-1061", "1060-1060", "1062-1062", "1061-1060", "x"])
def test_only_declared_final_seeds_can_run(seeds: str, ready: Path) -> None:
    assert command("--final", "--seeds", seeds) != 0
    assert not list((ready / FINAL).glob("seed-*"))


@pytest.fixture(scope="module")
def finished(
    rehearsed: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, Any]]:
    """A final run that crashed in a condition, was started again, and is complete."""
    root = tmp_path_factory.mktemp("finished") / "repo"
    copy_repository(rehearsed, root, "db")
    seen: dict[str, Any] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        with fake_lift(pose_dependent) as fake, pytest.MonkeyPatch.context() as counting:
            stores = OpenStores(counting)
            # After calibration, base and finish_rule, in the middle of the vector run.
            fake.fail_at = ("execute", 64 + 4 + 4 + 2)
            try:
                seen["crash"] = command("--final", "--seeds", "1061-1061")
            except RuntimeError as error:
                seen["crash"] = error
            seen["open"] = len(stores.now)
            seen["after crash"] = sorted(p.name for p in (root / FINAL).glob("seed-*"))
            partial = root / FINAL / "seed-1061.partial"
            seen["partial"] = {
                p.relative_to(partial).as_posix(): sha256(p)
                for p in partial.rglob("*")
                if p.is_file()
            }
            seen["incomplete"] = command("--verify-complete")
        with fake_lift(pose_dependent) as fake:
            seen["restart"] = command("--final")
            seen["executed"] = fake.count("execute")
            fake.clear()
            seen["verify"] = command("--verify-complete")
            seen["again"] = command("--final")
            seen["executed again"] = fake.count("execute")
    return root, seen


def test_a_crash_keeps_the_partial_seed_and_starts_again(
    finished: tuple[Path, dict[str, Any]],
) -> None:
    root, seen = finished
    assert seen["crash"] != 0
    assert seen["after crash"] == ["seed-1061.partial"]  # nothing looks finished
    assert seen["open"] == 0
    assert seen["incomplete"] == 1
    assert (seen["restart"], seen["executed"]) == (0, 64 + 14 * 4)  # from the beginning
    kept = root / FINAL / "seed-1061.interrupted-1"
    now = {p.relative_to(kept).as_posix(): sha256(p) for p in kept.rglob("*") if p.is_file()}
    assert len(seen["partial"]) > 100
    assert seen["partial"].items() <= now.items()  # nothing lost or changed
    assert sorted(p.name for p in (root / FINAL).glob("seed-*")) == [
        "seed-1061",
        "seed-1061.interrupted-1",
    ]
    assert seen["verify"] == 0


def test_a_complete_final_run_is_never_repeated(finished: tuple[Path, dict[str, Any]]) -> None:
    _, seen = finished
    assert (seen["again"], seen["executed again"]) == (3, 0)


class ReachedError(Exception):
    """Raised instead of the first simulation of a seed, to show that nothing refused."""


@pytest.fixture
def started(
    finished: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """The final run after `run.json` was written, but with its only seed still to do."""
    root = tmp_path / "started"
    copy_repository(finished[0], root, "db", "seed-1061*", ".seed-*")

    def reached(*args: Any, **kwargs: Any) -> None:
        raise ReachedError

    monkeypatch.setattr(runner, "simulate_calibration", reached)
    monkeypatch.chdir(root)
    return root


@pytest.mark.parametrize("field", [None, "commit", "command", "started_at"])
def test_a_started_run_continues_under_the_same_identity(field: str | None, started: Path) -> None:
    path = started / FINAL / "run.json"
    if field:
        path.write_text(json.dumps(json.loads(path.read_text()) | {field: "other"}, indent=1))
    before = path.read_bytes()
    with pytest.raises(ReachedError):
        command("--final")
    assert path.read_bytes() == before  # the first start is what counts


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "mode",
        "versions",
        "config_sha256",
        "preregistration_sha256",
        "regimes_sha256",
        "frozen_store_sha256",
        "source_sha256",
    ],
)
def test_a_started_run_refuses_another_identity(field: str, started: Path) -> None:
    path = started / FINAL / "run.json"
    content = json.loads(path.read_text())
    assert field in content
    path.write_text(json.dumps(content | {field: "other"}, indent=1) + "\n")
    assert command("--final") == 3


def test_a_deleted_run_file_is_remembered_by_git(started: Path) -> None:
    path = started / FINAL / "run.json"
    content = path.read_bytes()
    path.unlink()
    with pytest.raises(ReachedError):  # never committed: a first start
        command("--final")
    # Without any seed directory, only the history can tell that there was a run.
    (started / FINAL / "seed-1061.partial").rename(started / "elsewhere")
    path.write_bytes(content)
    commit_all(started, "exports")
    path.unlink()
    assert command("--final") == 3
    commit_all(started, "the deletion is committed too")
    assert command("--final") == 3
    assert not path.exists()


def test_a_locked_seed_is_left_alone(started: Path) -> None:
    partial = started / FINAL / "seed-1061.partial"
    partial.mkdir()
    (partial / "sign").write_text("another process works here")
    with (started / FINAL / ".seed-1061.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert command("--final") != 0
        assert [p.name for p in partial.iterdir()] == ["sign"]
        assert not (started / FINAL / "seed-1061.interrupted-1").exists()
    # The lock file remains, but nobody holds it: the partial seed is an interrupted one.
    with pytest.raises(ReachedError):
        command("--final")
    assert (started / FINAL / "seed-1061.interrupted-1" / "sign").exists()


def test_a_repeated_rehearsal_keeps_the_old_one(
    ready: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reached(*args: Any, **kwargs: Any) -> None:
        raise ReachedError

    monkeypatch.setattr(runner, "simulate_calibration", reached)
    before = sha256(ready / REHEARSAL / "main" / "seed-1060" / "attempts.csv")
    with pytest.raises(ReachedError):
        command("--rehearsal")
    kept = ready / REHEARSAL / "main.superseded-1" / "seed-1060" / "attempts.csv"
    assert sha256(kept) == before


# --- No old pass survives -------------------------------------------------------------------------


def stopped(*arguments: str) -> int | BaseException:
    """The exit code of a command, or what stopped it."""
    try:
        return command(*arguments)
    except (Exception, KeyboardInterrupt) as error:
        return error


def rehearsal_passed(root: Path) -> object:
    return json.loads((root / REHEARSAL / "summary.json").read_text())["passed"]


def assert_final_refuses(root: Path) -> None:
    assert command("--final") == 3
    assert not list((root / FINAL).glob("seed-*"))


@pytest.fixture
def quick(ready: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A passed rehearsal whose single runs verify at once, and nothing can be simulated.

    What is left is the order of the steps around the verification, which is what B2 is about.
    """

    def verified(*args: Any, **kwargs: Any) -> list[str]:
        return []

    def reached(*args: Any, **kwargs: Any) -> None:
        raise ReachedError

    monkeypatch.setattr(runner, "verify_runs", verified)
    monkeypatch.setattr(runner, "simulate_calibration", reached)
    return ready


def test_only_a_completed_verification_passes(quick: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The control for the cases below: without damage, final runs start."""
    assert rehearsal_passed(quick) is True
    seen = []

    def verified(*args: Any, **kwargs: Any) -> list[str]:
        seen.append(rehearsal_passed(quick))
        return []

    monkeypatch.setattr(runner, "verify_runs", verified)
    assert command("--verify-rehearsal") == 0
    assert seen and not any(seen)  # withdrawn before anything is checked
    assert rehearsal_passed(quick) is True
    summary = json.loads((quick / REHEARSAL / "summary.json").read_text())
    assert sha256(quick / REHEARSAL / "main" / "run.json") in summary.values()
    with pytest.raises(ReachedError):
        command("--final")


@pytest.mark.parametrize(
    ("times", "overlapped"),
    [
        pytest.param([(0, 10), (0, 10)], True, id="same moment"),
        pytest.param([(0, 10), (9, 19)], True, id="partly"),
        pytest.param([(9, 19), (0, 10)], True, id="second first, partly"),
        pytest.param([(0, 30), (10, 20)], True, id="within"),
        pytest.param([(0, 10), (11, 20)], False, id="apart"),
        pytest.param([(11, 20), (0, 10)], False, id="second first, apart"),
    ],
)
def test_latency_is_concurrent_only_if_the_replicas_overlapped(
    times: list[tuple[int, int]], overlapped: bool, quick: Path
) -> None:
    for number, (start, finish) in enumerate(times, start=1):
        path = quick / REHEARSAL / f"replica-{number}" / "seed-1060" / "seed.json"
        ran = {
            "started_at": f"2026-01-01T00:{start:02}:00+00:00",
            "finished_at": f"2026-01-01T00:{finish:02}:00+00:00",
        }
        path.write_text(json.dumps(json.loads(path.read_text()) | ran, indent=1) + "\n")
    assert command("--verify-rehearsal") == 0
    summary = json.loads((quick / REHEARSAL / "summary.json").read_text())
    assert summary["replicas_overlapped"] is overlapped
    concurrent = [value for key, value in summary.items() if "concurrent" in key and value]
    assert bool(concurrent) is overlapped


CLOCK_SET_BACK = {
    "started_at": "2026-01-01T00:10:00+00:00",
    "finished_at": "2026-01-01T00:05:00+00:00",
}


def edit_seed(path: Path, changes: Mapping[str, Any]) -> None:
    """None removes a field."""
    content = json.loads(path.read_text()) | changes
    kept = {key: value for key, value in content.items() if value is not None}
    path.write_text(json.dumps(kept, indent=1) + "\n")


@pytest.mark.parametrize("numbers", [(1,), (2,), (1, 2)])
def test_a_replica_whose_clock_was_set_back_has_an_unknown_overlap(
    numbers: tuple[int, ...], quick: Path
) -> None:
    for number in numbers:
        replica = quick / REHEARSAL / f"replica-{number}"
        edit_seed(replica / "seed-1060" / "seed.json", CLOCK_SET_BACK)
    assert command("--verify-rehearsal") == 0
    summary = json.loads((quick / REHEARSAL / "summary.json").read_text())
    assert summary["passed"] is True
    assert "replicas_overlapped" in summary and summary["replicas_overlapped"] is None
    assert not [key for key, value in summary.items() if "concurrent" in key and value]


@pytest.mark.parametrize("changes", [{"finished_at": None}, {"started_at": "yesterday"}])
def test_a_replica_without_a_readable_time_does_not_pass(
    changes: dict[str, Any], quick: Path
) -> None:
    edit_seed(quick / REHEARSAL / "replica-2" / "seed-1060" / "seed.json", changes)
    assert stopped("--verify-rehearsal") != 0
    assert rehearsal_passed(quick) is False


START = {
    "rehearsal": ("--rehearsal",),
    "replica 1": ("--rehearsal", "--replica", "1"),
    "replica 2": ("--rehearsal", "--replica", "2"),
}


@pytest.mark.parametrize("arguments", START.values(), ids=START)
def test_a_started_rehearsal_withdraws_the_pass(
    arguments: tuple[str, ...], quick: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []

    def reached(*args: Any, **kwargs: Any) -> None:
        seen.append(rehearsal_passed(quick))
        raise ReachedError

    with monkeypatch.context() as patch:
        patch.setattr(runner, "simulate_calibration", reached)
        assert isinstance(stopped(*arguments), ReachedError)
    assert seen == [False]
    assert rehearsal_passed(quick) is False
    assert_final_refuses(quick)


@pytest.mark.parametrize("arguments", START.values(), ids=START)
def test_the_pass_is_withdrawn_before_the_old_run_is_moved(
    arguments: tuple[str, ...], quick: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved = "main" if len(arguments) == 1 else f"replica-{arguments[-1]}"
    rename = os.rename

    def fail(source: Any, target: Any, **kwargs: Any) -> None:
        if Path(source).name == moved:
            raise OSError("no more moves")
        rename(source, target, **kwargs)

    monkeypatch.setattr(os, "rename", fail)
    assert isinstance(stopped(*arguments), OSError)
    assert (quick / REHEARSAL / moved).exists()
    assert rehearsal_passed(quick) is False
    assert_final_refuses(quick)


@pytest.mark.parametrize("arguments", [*START.values(), ("--verify-rehearsal",)])
def test_the_pass_is_withdrawn_atomically(
    arguments: tuple[str, ...], quick: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the summary cannot be replaced, it stays whole and nothing starts."""
    summary = quick / REHEARSAL / "summary.json"
    before = summary.read_bytes()
    main = sha256(quick / REHEARSAL / "main" / "seed-1060" / "attempts.csv")
    refused = []

    def guard(move: Callable[..., None]) -> Callable[..., None]:
        def moving(source: Any, target: Any, **kwargs: Any) -> None:
            if Path(target).name == summary.name:
                refused.append(source)
                raise OSError("cannot replace the summary")
            move(source, target, **kwargs)

        return moving

    monkeypatch.setattr(os, "rename", guard(os.rename))
    monkeypatch.setattr(os, "replace", guard(os.replace))
    result = stopped(*arguments)
    assert refused  # written elsewhere first, then moved into place
    assert result != 0 and not isinstance(result, ReachedError)
    assert summary.read_bytes() == before
    assert sha256(quick / REHEARSAL / "main" / "seed-1060" / "attempts.csv") == main


def garbled(name: str) -> Callable[[Path], None]:
    return lambda base: (base / name).write_text("{") and None


def missing(name: str) -> Callable[[Path], None]:
    return lambda base: (base / name).unlink()


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(garbled("main/run.json"), id="unreadable run.json"),
        pytest.param(missing("main/run.json"), id="no run.json"),
        pytest.param(garbled("replica-1/run.json"), id="unreadable run.json of replica 1"),
        pytest.param(garbled("replica-2/run.json"), id="unreadable run.json of replica 2"),
        pytest.param(garbled("main/seed-1060/seed.json"), id="unreadable seed.json"),
        *(
            pytest.param(missing(f"{run}/seed-1060/{name}"), id=f"no {name} in {run}")
            for run in ("main", "replica-1", "replica-2")
            for name in ("attempts.csv", "timings.csv")
        ),
        pytest.param(
            lambda base: (base / "main" / "seed-1060").rename(base / "gone") and None,
            id="no main seed",
        ),
    ],
)
def test_a_verification_that_stops_early_leaves_no_pass(
    damage: Callable[[Path], None], quick: Path, tmp_path: Path
) -> None:
    base = quick / REHEARSAL
    whole = tmp_path / "whole"
    shutil.copytree(base, whole)
    damage(base)
    assert stopped("--verify-rehearsal") != 0
    assert rehearsal_passed(quick) is False
    # Repaired, so that only the withdrawn pass can stop the final runs.
    withdrawn = (base / "summary.json").read_bytes()
    shutil.copytree(whole, base, dirs_exist_ok=True)
    (base / "summary.json").write_bytes(withdrawn)
    assert_final_refuses(quick)
    assert command("--verify-rehearsal") == 0
    require_final_ready(quick, load_settings(CONFIG))


@pytest.mark.parametrize("function", ["build_summary", "render_report"])
@pytest.mark.parametrize("error", [ValidationError, RuntimeError, KeyboardInterrupt])
def test_a_report_error_leaves_no_pass(
    function: str, error: type[BaseException], quick: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise error("no report")

    with monkeypatch.context() as patch:
        patch.setattr(report, function, fail)
        assert stopped("--verify-rehearsal") != 0
    assert rehearsal_passed(quick) is False
    assert_final_refuses(quick)


def test_final_refuses_another_main_run_than_the_verified_one(quick: Path) -> None:
    path = quick / REHEARSAL / "main" / "run.json"
    good = path.read_bytes()
    # A field that no identity covers: only the hash of the file can show it.
    path.write_text(json.dumps(json.loads(good) | {"started_at": "2026-01-01"}, indent=1) + "\n")
    assert_final_refuses(quick)
    path.unlink()
    assert_final_refuses(quick)
    path.write_bytes(good)
    require_final_ready(quick, load_settings(CONFIG))
    # And a summary that names no main run, as before this rule.
    summary = quick / REHEARSAL / "summary.json"
    kept = {k: v for k, v in json.loads(summary.read_text()).items() if v != sha256(path)}
    summary.write_text(json.dumps(kept, indent=1) + "\n")
    assert_final_refuses(quick)


# --- The proof of the freeze ----------------------------------------------------------------------

MANIFEST = Path(".pipeline/frozen.sha256")
PREREGISTRATION = Path(".pipeline/preregistration.md")
FROZEN = (str(CONFIG), str(PREREGISTRATION), "configs/regimes.toml")


@pytest.fixture
def proven(
    finished: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Complete final runs, committed, without the databases."""
    root = tmp_path / "proven"
    copy_repository(finished[0], root, "db", "*.interrupted-1", ".seed-*")
    commit_all(root, "final exports")
    monkeypatch.chdir(root)
    return root


def verify_exports() -> int:
    return command("--verify-complete", "--exports-only")


def change_run(root: Path, **changes: Any) -> None:
    """Change the final run.json. Each seed.json agrees, so that only the new checks can object."""
    path = root / FINAL / "run.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | changes, indent=1) + "\n")
    seed = root / FINAL / "seed-1061" / "seed.json"
    content = json.loads(seed.read_text()) | {"run_sha256": sha256(path)}
    seed.write_text(json.dumps(content, indent=1) + "\n")


def edit_summary(root: Path, change: Callable[[dict[str, Any]], object]) -> None:
    path = root / REHEARSAL / "summary.json"
    content = json.loads(path.read_text())
    change(content)
    path.write_text(json.dumps(content, indent=1) + "\n")


def edit_entry(root: Path, name: str, how: str) -> None:
    lines = (root / MANIFEST).read_text().splitlines()
    assert sum(line.endswith(f"  {name}") for line in lines) == 1
    kept = [line for line in lines if not line.endswith(f"  {name}")]
    if how == "different":
        kept.append(f"{'0' * 64}  {name}")
    (root / MANIFEST).write_text("".join(f"{line}\n" for line in kept))


def commit_with(root: Path, change: Callable[[], object]) -> str:
    """A commit in which the manifest was different. The commit after it is as before."""
    good = (root / MANIFEST).read_bytes()
    change()
    commit_all(root, "manifest as it was")
    commit = git(root, "rev-parse", "HEAD").strip()
    (root / MANIFEST).write_bytes(good)
    commit_all(root, "entries added")
    return commit


def another_preregistration_recorded(root: Path) -> None:
    """The final runs and the rehearsal agree, but on another text than the file has."""
    change_run(root, preregistration_sha256="0" * 64)
    edit_summary(root, lambda s: s["identity"].update(preregistration_sha256="0" * 64))


def rewritten_preregistration(root: Path) -> None:
    """The hypotheses are changed after the results, and frozen again."""
    with PREREGISTRATION.open("a") as stream:
        stream.write("H1 was never the primary hypothesis.\n")
    edit_entry(root, str(PREREGISTRATION), "missing")
    freeze(root, str(PREREGISTRATION))
    commit_all(root)


Damage = Callable[[Path], object]


def frozen_later(name: str, how: str) -> Damage:
    return lambda root: change_run(
        root, commit=commit_with(root, lambda: edit_entry(root, name, how))
    )


def entry_now(name: str, how: str) -> Damage:
    return lambda root: edit_entry(root, name, how)


def in_summary(change: Callable[[dict[str, Any]], object]) -> Damage:
    return lambda root: edit_summary(root, change)


IDENTITY = (
    "schema_version versions config_sha256 preregistration_sha256 regimes_sha256 "
    "frozen_store_sha256 source_sha256"
).split()


def other_identity(field: str) -> Damage:
    return in_summary(lambda summary: summary["identity"].update({field: "other"}))


def without_identity(field: str) -> Damage:
    return in_summary(lambda summary: summary["identity"].pop(field))


# Each breaks one point only. The word must be in the message.
UNPROVEN: dict[str, tuple[Damage, str]] = {
    "another preregistration recorded": (another_preregistration_recorded, "preregistration"),
    "preregistration rewritten and frozen again": (rewritten_preregistration, "preregistration"),
    **{f"{how} entry now: {name}": (entry_now(name, how), name)
       for how in ("missing", "different") for name in FROZEN},
    **{f"{how} entry at the recorded commit: {name}": (frozen_later(name, how), name)
       for how in ("missing", "different") for name in FROZEN},
    "no manifest at the recorded commit": (
        lambda root: change_run(root, commit=commit_with(root, (root / MANIFEST).unlink)),
        "commit",
    ),
    "unknown commit": (lambda root: change_run(root, commit="0" * 40), "0" * 40),
    "no commit": (lambda root: change_run(root, commit=None), "commit"),
    **{f"rehearsed with another {field}": (other_identity(field), field) for field in IDENTITY},
    "final runs with other sources": (
        lambda root: change_run(root, source_sha256="0" * 64), "source_sha256"
    ),
    **{f"rehearsed without {field}": (without_identity(field), field) for field in IDENTITY},
    **{
        f"mode {mode}": (lambda root, mode=mode: change_run(root, mode=mode), "mode")
        for mode in ("rehearsal", "other", None)
    },
    "rehearsal without identity": (in_summary(lambda s: s.pop("identity")), "rehearsal"),
    "rehearsal failed": (in_summary(lambda s: s.update(passed=False)), "rehearsal"),
    "rehearsal with passed as text": (in_summary(lambda s: s.update(passed="true")), "rehearsal"),
    "rehearsal without passed": (in_summary(lambda s: s.pop("passed")), "rehearsal"),
    "no rehearsal summary": (
        lambda root: (root / REHEARSAL / "summary.json").unlink(), "summary.json"
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", list(UNPROVEN))
def test_complete_runs_without_proof_of_the_freeze_fail(
    name: str, proven: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    damage, word = UNPROVEN[name]
    damage(proven)
    capsys.readouterr()
    assert verify_exports() == 1
    assert word in capsys.readouterr().err


def test_each_point_of_the_proof_has_its_own_message(
    proven: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = {p: p.read_bytes() for d in (".pipeline", FINAL, REHEARSAL)
            for p in (proven / d).rglob("*") if p.is_file()}  # fmt: skip
    config = str(CONFIG)
    messages = []
    for name in (
        "another preregistration recorded",
        f"missing entry now: {config}",
        f"missing entry at the recorded commit: {config}",
        "unknown commit",
        "rehearsed with another source_sha256",
        "rehearsal failed",
    ):
        UNPROVEN[name][0](proven)
        capsys.readouterr()
        verify_exports()
        messages.append(capsys.readouterr().err.strip())
        for path, content in kept.items():
            path.write_bytes(content)
    assert all(len(message.splitlines()) == 1 for message in messages), messages
    assert len(set(messages)) == len(messages)


def change_report(root: Path) -> None:
    path = root / "src" / "episodic_memory" / "evaluation" / "report.py"
    path.parent.mkdir(parents=True)
    path.write_text("WORDING = 'clearer'\n")


def freeze_more(root: Path) -> None:
    freeze(root, "pyproject.toml")
    commit_all(root)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda root: None, id="unchanged"),
        pytest.param(change_report, id="report.py"),
        pytest.param(committed(change_report), id="report.py committed"),
        pytest.param(freeze_more, id="more files frozen later"),
    ],
)
def test_changes_after_the_final_runs_that_keep_the_proof(
    change: Callable[[Path], None], proven: Path
) -> None:
    """Recorded values are compared with recorded values, never with the current sources."""
    change(proven)
    assert verify_exports() == 0


def test_the_full_verification_also_checks_the_proof_and_the_store(
    finished: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "full"
    copy_repository(finished[0], root, "*.interrupted-1")
    monkeypatch.chdir(root)
    edit_summary(root, lambda summary: summary.update(passed=False))
    assert command("--verify-complete") == 1
    edit_summary(root, lambda summary: summary.update(passed=True))
    good = (root / STORE).read_bytes()
    append(str(STORE))(root)
    assert command("--verify-complete") == 1
    assert verify_exports() == 0  # says that it skips the databases
    (root / STORE).write_bytes(good)
    assert command("--verify-complete") == 0


def test_a_final_seed_whose_clock_was_set_back_is_kept(proven: Path) -> None:
    path = proven / FINAL / "seed-1061" / "seed.json"
    good = path.read_text()
    edit_seed(path, CLOCK_SET_BACK)
    assert verify_exports() == 0
    assert report.main(["--config", str(CONFIG)]) == 0
    assert report.main(["--config", str(CONFIG), "--check"]) == 0
    for changes in ({"started_at": None}, {"finished_at": None}, {"finished_at": "yesterday"}):
        path.write_text(good)
        edit_seed(path, changes)
        assert verify_exports() == 1, changes
        assert report.main(["--config", str(CONFIG)]) == 1, changes


# --- Files that macOS adds to a run's own trajectories --------------------------------------------


def add_macos_files(seed: Path) -> None:
    directories = list((seed / "db").glob("*_trajectories"))
    assert len(directories) == 14
    for directory in directories:
        (directory / ".DS_Store").write_bytes(b"x" * 6148)
        (directory / "._00000001.npz").write_bytes(b"x" * 163)


def test_macos_files_added_after_a_seed_finished_change_nothing(
    finished: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = copy_repository(finished[0], tmp_path / "repo", "*.interrupted-1")
    monkeypatch.chdir(root)
    assert report.main(["--config", str(CONFIG)]) == 0
    seed = root / FINAL / "seed-1061"
    add_macos_files(seed)
    assert command("--verify-complete") == 0
    assert report.main(["--config", str(CONFIG), "--check"]) == 0
    # Anything else is still found, one unknown file at a time.
    for name in ("notes.txt", ".hidden", ".00009999.npz.tmp"):
        stray = seed / "db" / "frozen-flat.sqlite_trajectories" / name
        stray.write_bytes(b"x")
        assert command("--verify-complete") == 1, name
        stray.unlink()


def test_macos_files_present_at_the_final_check_change_nothing(
    ready: Path, finished: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    export = runner.export_seed

    def exporting(directory: Path, *args: Any, **kwargs: Any) -> Any:
        if directory.name == "seed-1061.partial":
            add_macos_files(directory)
        return export(directory, *args, **kwargs)

    with fake_lift(pose_dependent):
        monkeypatch.setattr(runner, "export_seed", exporting)
        assert command("--final") == 0
    seed = ready / FINAL / "seed-1061"
    assert (seed / "db" / "online-graph.sqlite_trajectories" / ".DS_Store").exists()
    for name in DETERMINISTIC:
        assert sha256(seed / name) == sha256(finished[0] / FINAL / "seed-1061" / name)
    for row in read_csv(seed / "runs.csv"):
        name = f"{row['track']}-{row['condition']}.sqlite_trajectories"
        size = sum(p.stat().st_size for p in (seed / "db" / name).glob("[0-9]*.npz"))
        assert int(row["trajectory_bytes"]) == size
    assert command("--verify-complete") == 0


# --- The files of the shared store ----------------------------------------------------------------

STORE_TRAJECTORIES = STORE.with_name(f"{STORE.name}_trajectories")


def without_directory(directory: Path) -> None:
    directory.rename(directory.with_name("elsewhere"))


def one_too_few(directory: Path) -> None:
    next(directory.glob("*.npz")).unlink()


def one_too_many(directory: Path) -> None:
    (directory / "extra.npz").write_bytes(b"x")


def another_file_instead(directory: Path) -> None:
    """64 files, but only 63 trajectories."""
    one_too_few(directory)
    (directory / ".DS_Store").write_bytes(b"x")


@pytest.mark.parametrize("arguments", [("--final",), ("--rehearsal",)], ids=" ".join)
@pytest.mark.parametrize(
    "change", [without_directory, one_too_few, one_too_many, another_file_instead]
)
def test_a_store_without_exactly_its_trajectories_is_refused_first(
    change: Callable[[Path], None], arguments: tuple[str, ...], quick: Path
) -> None:
    directory = quick / STORE_TRAJECTORIES
    assert len(list(directory.glob("*.npz"))) == 64
    change(directory)
    assert stopped(*arguments) == 3  # `quick` raises if anything is simulated


def test_other_files_beside_the_trajectories_are_ignored(quick: Path) -> None:
    (quick / STORE_TRAJECTORIES / ".DS_Store").write_bytes(b"x")
    assert isinstance(stopped("--final"), ReachedError)


def test_a_stray_file_between_two_final_seeds_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    with fake_lift(pose_dependent):
        prepare_repository(root, attempts_per_block=1)
        monkeypatch.chdir(root)
        # A rehearsal passed on paper, because this is about the two final seeds.
        identity = run_identity(root, load_settings(CONFIG))
        main = root / REHEARSAL / "main" / "run.json"
        main.parent.mkdir(parents=True)
        main.write_text(json.dumps(identity | {"mode": "rehearsal"}) + "\n")
        summary = {"schema_version": 1, "passed": True, "identity": identity}
        summary["run_sha256"] = sha256(main)
        (root / REHEARSAL / "summary.json").write_text(json.dumps(summary) + "\n")

        assert command("--final", "--seeds", "1060-1060") == 0
        (root / STORE_TRAJECTORIES / ".DS_Store").write_bytes(b"x" * 6148)
        assert command("--final", "--seeds", "1061-1061") == 0
    size = (root / STORE).stat().st_size
    size += sum(path.stat().st_size for path in (root / STORE_TRAJECTORIES).glob("*.npz"))
    for seed in FINAL_SEEDS:
        record = json.loads((root / FINAL / f"seed-{seed}" / "seed.json").read_text())
        assert record["frozen_store_bytes"] == size
    assert command("--verify-complete") == 0
    assert report.main(["--config", str(CONFIG)]) == 0
    assert report.main(["--config", str(CONFIG), "--check"]) == 0


def test_a_deleted_finished_seed_is_remembered_by_git(
    proven: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def reached(*args: Any, **kwargs: Any) -> None:
        raise ReachedError

    monkeypatch.setattr(runner, "simulate_calibration", reached)
    (proven / FINAL / "seed-1061").rename(proven / "elsewhere")
    for message in (None, "the deletion is committed too"):
        if message:
            commit_all(proven, message)
        capsys.readouterr()
        assert command("--final") == 3
        assert "1061" in capsys.readouterr().err
        assert not list((proven / FINAL).glob("seed-*"))


def test_the_identity_covers_the_sources(ready: Path) -> None:
    settings = load_settings(CONFIG)
    first = run_identity(ready, settings)
    assert run_identity(ready, settings) == first
    (ready / "notes.txt").write_text("irrelevant")
    assert run_identity(ready, settings)["source_sha256"] == first["source_sha256"]
    seen = {json.dumps(first["source_sha256"])}
    for change in (
        append("src/library.py"),
        append("src/schema.sql"),
        append("pyproject.toml"),
        append("uv.lock"),
        add_source,
    ):
        change(ready)
        seen.add(json.dumps(run_identity(ready, settings)["source_sha256"]))
    assert len(seen) == 6


class LongRun(NamedTuple):
    printed: str
    attempts: list[dict[str, str]]


@pytest.fixture(scope="module")
def long_run(built_world: World, tmp_path_factory: pytest.TempPathFactory) -> LongRun:
    """Base and graph with blocks of ten, where no grasp holds a glossy cube."""

    def nothing_holds(fake: FakeLift) -> OutcomeLabel:
        glossy = fake.regime.sliding_friction < 0.5
        return OutcomeLabel.SLIP_DURING_LIFT if glossy else OutcomeLabel.SUCCESS

    settings = dataclasses.replace(
        built_world.settings,
        attempts_per_block=10,
        conditions=tuple(c for c in built_world.settings.conditions if c.name in ("base", "graph")),
    )
    directory = tmp_path_factory.mktemp("long") / "run"
    root, setup = built_world.root, built_world.setup
    output = io.StringIO()
    with (
        fake_lift(nothing_holds),
        pytest.MonkeyPatch.context() as patch,
        contextlib.redirect_stdout(output),
        contextlib.redirect_stderr(output),
    ):
        patch.chdir(root)
        run_seeds(root, directory, (SEED,), settings, setup, mode="final")
    return LongRun(output.getvalue(), read_csv(directory / "seed-1060" / "attempts.csv"))


def test_recall_counts_at_most_the_evidence_budget(long_run: LongRun) -> None:
    online = [row for row in long_run.attempts if is_graph(row)]
    assert {row["candidate_id"] for row in online} == {"standard_0"}  # nothing is better
    # Before online glossy attempt n (from 0), standard has 8 + n glossy failures, and the other
    # three families have 8 each. Three candidates share a family, and each counts at most 16.
    possible = [int(row["failure_possible"]) for row in online if row["finish"] == "glossy"]
    assert possible == [3 * (min(8 + n, 16) + 3 * 8) for n in range(20)]
    assert possible[-1] == 120  # without the limit it would be 153
    assert all(int(row["failure_hits"]) <= int(row["failure_possible"]) for row in online)
    slips = [int(row["glossy_slip_before"]) for row in online if row["finish"] == "glossy"]
    assert slips == list(range(32, 52))  # 32 in calibration, and every one since


def test_progress_lines_show_no_outcome(long_run: LongRun) -> None:
    """A final run is not to be judged while it runs."""
    printed = long_run.printed.lower()
    assert "1060" in printed and "graph" in printed
    for word in ("success", "slip", "drop", "return", "override"):
        assert word not in printed, printed
