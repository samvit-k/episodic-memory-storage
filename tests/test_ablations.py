"""Checklist 6.3, ablations: each condition removes exactly what its name says."""

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from eval_helpers import (
    ABLATIONS,
    CONDITIONS,
    MEMORY,
    config_content,
    same_finish_everywhere,
    without_history,
    write_config,
)
from lift_helpers import REGIMES, SEED
from memory_helpers import (
    Attempt,
    calibration_attempts,
    fill,
    lift_candidate,
    lift_candidates,
    lift_context,
    make_config,
    random_attempts,
    reference_evidence,
    rows,
    table_contents,
)

from episodic_memory import EpisodicMemory, MemoryConfig, RankedCandidates, ValidationError
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA
from episodic_memory.adapters.lift.regimes import LiftSetup, load_lift_setup
from episodic_memory.core.config import used_categories
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.evaluation.evidence_sources import ShuffledOutcomes, shuffled_donors
from episodic_memory.evaluation.settings import (
    EvalSettings,
    condition_config,
    drop_feature,
    load_settings,
)
from episodic_memory.storage.field_mapping import ignored_relations
from episodic_memory.storage.sqlite_store import SqliteStore, check_store

NO_FINISH = drop_feature(LIFT_FEATURE_SCHEMA, "finish")
NO_HISTORY = drop_feature(LIFT_FEATURE_SCHEMA, "recent_history")
ATTEMPTS = [*calibration_attempts(), *random_attempts(3, 60)]


def open_filled(directory: Path, variant: str, **changes: Any) -> tuple[Path, MemoryConfig]:
    path, config = directory / f"{variant}.sqlite", make_config(variant, **changes)
    fill(EpisodicMemory.open(path, config), ATTEMPTS)
    return path, config


# --- Zero-weight features -------------------------------------------------------------------------


def test_drop_feature_changes_one_weight_and_the_version() -> None:
    for group, version, schema in (
        ("finish", "lift-features-1/no-finish", NO_FINISH),
        ("recent_history", "lift-features-1/no-recent-history", NO_HISTORY),
    ):
        assert schema.version == version
        for old, new in zip(LIFT_FEATURE_SCHEMA.groups, schema.groups, strict=True):
            weight = 0.0 if old.name == group else old.weight
            assert new == dataclasses.replace(old, weight=weight)
        assert schema.context_only == LIFT_FEATURE_SCHEMA.context_only
        assert schema.history_length == LIFT_FEATURE_SCHEMA.history_length
    with pytest.raises(ValidationError):
        drop_feature(LIFT_FEATURE_SCHEMA, "colour")


def test_a_zero_weight_category_is_unused_in_match_and_graph() -> None:
    assert used_categories(LIFT_FEATURE_SCHEMA) == used_categories(NO_HISTORY) == {"finish"}
    assert used_categories(NO_FINISH) == frozenset()
    assert ignored_relations(LIFT_FEATURE_SCHEMA) == ignored_relations(NO_HISTORY) == frozenset()
    assert ignored_relations(NO_FINISH) == {"HAS_CONTEXT"}


def assert_reference(
    ranked: RankedCandidates, attempts: dict[int, Attempt], context: Any, variant: str
) -> None:
    for scored in ranked.candidates:
        expected = reference_evidence(attempts, context, scored.candidate, variant, 0.5)
        actual = scored.evidence.records
        assert [(r.decision_id, r.hops) for r in actual] == [
            (r.decision_id, r.hops) for r in expected
        ]
        assert [r.weight for r in actual] == pytest.approx([r.weight for r in expected])


@pytest.mark.parametrize("variant", MEMORY)
def test_no_finish_cannot_tell_the_finishes_apart(variant: str, tmp_path: Path) -> None:
    path, config = open_filled(tmp_path, variant, feature_schema=NO_FINISH)
    memory = EpisodicMemory.open(path, config)
    finish = {i: a.context.categorical["finish"] for i, a in enumerate(ATTEMPTS, start=1)}
    # The reference sees one finish everywhere, so it cannot use the finish at all.
    blind = {i: same_finish_everywhere(a) for i, a in enumerate(ATTEMPTS, start=1)}
    filled: set[str] = set()
    for rel_x in (0.02, 0.031, -0.1):
        matte, glossy = (
            memory.rerank(lift_context(f, rel_x=rel_x), lift_candidates())
            for f in ("matte", "glossy")
        )
        assert matte.candidates == glossy.candidates
        assert matte.selected_candidate_id == glossy.selected_candidate_id
        assert_reference(matte, blind, lift_context("matte", rel_x=rel_x), variant)
        for scored in glossy.candidates:
            filled |= {finish[i] for i in scored.evidence.expanded_ids}
            assert all(p.relation != "HAS_CONTEXT" for p in scored.evidence.graph_paths)
        if variant == "graph":
            assert any(scored.evidence.graph_paths for scored in glossy.candidates)
    assert filled == (set() if variant == "vector" else {"matte", "glossy"})

    # The edges are still written, and the store is still consistent.
    edges = rows(path, "SELECT count(*) AS n FROM graph_edges WHERE relation = 'HAS_CONTEXT'")
    assert edges == [{"n": len(ATTEMPTS)}]
    assert check_store(path, config) == ()


@pytest.mark.parametrize("variant", MEMORY)
def test_the_full_schema_does_tell_the_finishes_apart(variant: str, tmp_path: Path) -> None:
    """The control for the test above: with the normal weight the same queries differ."""
    path, config = open_filled(tmp_path, variant)
    memory = EpisodicMemory.open(path, config)
    contexts = [lift_context(f) for f in ("matte", "glossy")]
    matte, glossy = (memory.rerank(context, lift_candidates()) for context in contexts)
    assert matte.candidates != glossy.candidates
    attempts = dict(enumerate(ATTEMPTS, start=1))
    assert_reference(glossy, attempts, contexts[1], variant)
    if variant == "graph":
        relations = {p.relation for s in glossy.candidates for p in s.evidence.graph_paths}
        assert "HAS_CONTEXT" in relations


@pytest.mark.parametrize("variant", MEMORY)
def test_no_recent_history_ignores_the_recent_outcomes(variant: str, tmp_path: Path) -> None:
    path, config = open_filled(tmp_path, variant, feature_schema=NO_HISTORY)
    memory = EpisodicMemory.open(path, config)
    histories = ((), ("success",) * 5, ("slip_during_lift",) * 5, ("success", "missed_grasp"))
    ranked = [
        memory.rerank(lift_context("glossy", recent=recent), lift_candidates())
        for recent in histories
    ]
    assert all(other.candidates == ranked[0].candidates for other in ranked)
    blind = {i: without_history(a) for i, a in enumerate(ATTEMPTS, start=1)}
    assert_reference(ranked[1], blind, lift_context("glossy"), variant)

    # The control: with the normal weight the history does matter.
    (tmp_path / "full").mkdir()
    full = EpisodicMemory.open(*open_filled(tmp_path / "full", variant))
    first, second = (
        full.rerank(lift_context("glossy", recent=recent), lift_candidates())
        for recent in histories[:2]
    )
    assert first.candidates != second.candidates


# --- Shuffled memory ------------------------------------------------------------------------------


def expected_donors(seed: int, count: int) -> list[int]:
    return [int(k) + 1 for k in np.random.default_rng([seed, 20, count]).permutation(count)]


@pytest.mark.parametrize(("seed", "count"), [(1060, 64), (1061, 64), (1060, 65), (7, 1), (7, 0)])
def test_donors_are_the_declared_permutation(seed: int, count: int) -> None:
    donors = shuffled_donors(seed, count)
    assert donors.tolist() == expected_donors(seed, count)
    assert sorted(donors.tolist()) == list(range(1, count + 1))
    assert donors.dtype == np.int64


def test_shuffling_moves_outcomes_and_nothing_else(tmp_path: Path) -> None:
    path, config = open_filled(tmp_path, "graph")
    before = table_contents(path)
    store = SqliteStore(path, config)
    shuffled = ShuffledOutcomes(store, SEED)
    query = FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(
        lift_context("glossy"), lift_candidate("standard_0")
    )
    assert shuffled.latest_decision_id() == len(ATTEMPTS)
    changed = 0
    for cutoff in (len(ATTEMPTS), 64, 65, 45):
        donors = expected_donors(SEED, cutoff)
        calls: list[Callable[[Any], Any]] = [
            lambda s, c=cutoff: s.search(query, limit=1000, cutoff=c),
            lambda s, c=cutoff: s.search(query, limit=5, cutoff=c, action_family="cautious"),
            lambda s, c=cutoff: s.search(
                query, limit=9, cutoff=c, match={"finish": "glossy"}, exclude=(1, 2, 40)
            ),
            lambda s, c=cutoff: s.lookup(query, (3, 5, 8, 90), cutoff=c),
        ]
        for call in calls:
            real, moved = call(store), call(shuffled)
            assert real
            assert call(ShuffledOutcomes(store, SEED)) == moved  # repeatable
            for true, false in zip(real, moved, strict=True):
                donor = ATTEMPTS[donors[true.decision_id - 1] - 1].outcome
                assert false == dataclasses.replace(
                    true, succeeded=donor.label == "success", return_value=donor.return_value
                )
                changed += false != true
        everything = call_all(shuffled, query, cutoff)
        # A permutation: the successes among all records are as many as before.
        assert sorted(n.return_value for n in everything) == sorted(
            a.outcome.return_value for a in ATTEMPTS[:cutoff]
        )
        assert shuffled.expand((1, 3), cutoff=cutoff) == store.expand((1, 3), cutoff=cutoff)
    assert changed
    assert call_all(ShuffledOutcomes(store, SEED + 1), query, 64) != call_all(shuffled, query, 64)
    assert table_contents(path) == before


def call_all(store: Any, query: Any, cutoff: int) -> Any:
    return store.search(query, limit=1000, cutoff=cutoff)


# --- Conditions -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def setup() -> LiftSetup:
    return load_lift_setup(REGIMES)


@pytest.fixture
def settings(tmp_path: Path) -> EvalSettings:
    content = config_content(
        bandwidth={"value": 0.75, "selection_sha256": "a" * 64},
        frozen_store={"sha256": "0123456789abcdef" * 4},
    )
    return load_settings(write_config(tmp_path / "eval.toml", content))


CALIBRATED = "lift-mgmg-1/calibration-64/block-3/regimes-f2b2378a"
UNCALIBRATED = "lift-mgmg-1/calibration-0/block-3/regimes-f2b2378a"
CHANGES: dict[tuple[str, str], dict[str, Any]] = {
    ("online", "base"): {"variant": "base", "bandwidth": None},
    ("online", "finish_rule"): {"variant": "finish_rule", "bandwidth": None},
    ("online", "vector"): {"variant": "vector"},
    ("online", "flat"): {"variant": "flat"},
    ("online", "graph"): {},
    ("online", "no_finish"): {"feature_schema": NO_FINISH},
    ("online", "no_recent_history"): {"feature_schema": NO_HISTORY},
    ("online", "shuffled_memory"): {},
    ("online", "no_calibration"): {"regime_schedule_id": UNCALIBRATED},
    ("online", "critic_return_only"): {"critic_mode": "return_only"},
    ("online", "critic_risk_only"): {"critic_mode": "risk_only"},
    ("frozen", "vector"): {"variant": "vector"},
    ("frozen", "flat"): {"variant": "flat"},
    ("frozen", "graph"): {},
}


def test_each_condition_differs_from_graph_only_as_declared(
    settings: EvalSettings, setup: LiftSetup
) -> None:
    conditions = {condition.name: condition for condition in settings.conditions}
    assert set(ABLATIONS) < set(conditions)
    graph = condition_config(conditions["graph"], "online", SEED, setup, settings, mode="final")
    assert (graph.variant, graph.bandwidth, graph.seed) == ("graph", 0.75, SEED)
    assert (graph.critic_mode, graph.feature_schema) == ("combined", LIFT_FEATURE_SCHEMA)
    assert graph.regime_schedule_id == CALIBRATED
    assert graph.pose_sequence_id == "lift-poses-1/seed-1060"
    hashes = set()
    for mode in ("rehearsal", "final"):
        for (track, name), changes in CHANGES.items():
            experiment = f"m6-test-{mode}"
            if track == "frozen":
                experiment += "/store-0123456789ab"
                changes = changes | {"regime_schedule_id": UNCALIBRATED}
            expected = dataclasses.replace(
                graph,
                experiment_id=experiment,
                run_id=f"{experiment}/{track}/{name}/seed-1060",
                **changes,
            )
            actual = condition_config(conditions[name], track, SEED, setup, settings, mode=mode)
            assert actual == expected, (mode, track, name)
            hashes.add(actual.config_hash)
    assert len(hashes) == 28  # no two runs can be confused
    assert len(CHANGES) == sum(len(condition["tracks"]) for condition in CONDITIONS)


def test_every_condition_gets_the_same_schedule_per_seed(
    settings: EvalSettings, setup: LiftSetup
) -> None:
    for seed in (1060, 1061):
        configs = [
            condition_config(condition, track, seed, setup, settings, mode="final")
            for condition in settings.conditions
            for track in condition.tracks
        ]
        assert {config.pose_sequence_id for config in configs} == {f"lift-poses-1/seed-{seed}"}
        assert {config.seed for config in configs} == {seed}
        budgets = {
            json.dumps([config.max_evidence_records, config.evidence_weight_cap, config.bandwidth])
            for config in configs
            if config.uses_memory
        }
        assert budgets == {"[16, 8.0, 0.75]"}
