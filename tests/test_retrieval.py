"""Checklist 4.4: exact nearest-neighbour search over earlier committed records of one run.

Expected neighbours come from the brute force in memory_helpers, which shares no library code.
"""

import dataclasses
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest
from memory_helpers import (
    Attempt,
    execute,
    fill,
    lift_candidate,
    lift_candidates,
    lift_context,
    make_config,
    make_outcome,
    random_attempts,
    reference_neighbors,
    rows,
)

from episodic_memory import EpisodicMemory
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.core.types import FloatArray, Neighbor
from episodic_memory.storage.sqlite_store import SqliteStore

CONFIG = make_config("vector")
ALL = 10**6  # a cutoff past every record


def key(attempt: Attempt) -> FloatArray:
    return FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(attempt.context, attempt.candidate)


def build(path: Path, attempts: Sequence[Attempt]) -> SqliteStore:
    fill(EpisodicMemory.open(path, CONFIG), attempts)
    return SqliteStore(path, CONFIG)


def ids(neighbors: Sequence[Neighbor]) -> list[int]:
    return [neighbor.decision_id for neighbor in neighbors]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_search_equals_brute_force(tmp_path: Path, seed: int) -> None:
    attempts = random_attempts(seed, 60, ("standard", "yaw", "cautious"))
    store = build(tmp_path / "memory.db", attempts)
    stored = dict(enumerate(attempts, start=1))
    # Fresh queries, and stored keys whose repeats tie at distance 0.
    for query in random_attempts(seed + 100, 8, ("standard", "cautious")) + attempts[-8:]:
        for cutoff, limit in ((60, 60), (60, 7), (25, 16)):
            earlier = {i: a for i, a in stored.items() if i <= cutoff}
            expected = reference_neighbors(earlier, query.context, query.candidate)[:limit]
            actual = store.search(key(query), limit=limit, cutoff=cutoff)
            assert ids(actual) == [decision_id for _, decision_id in expected]
            for neighbor, (distance, decision_id) in zip(actual, expected, strict=True):
                source = stored[decision_id]
                assert neighbor.distance == pytest.approx(distance, abs=1e-9)
                assert neighbor.action_family == source.candidate.action_family
                assert neighbor.succeeded is (source.outcome.label == "success")
                assert neighbor.return_value == source.outcome.return_value  # raw, not clipped


def test_identical_vectors_order_by_decision_id(tmp_path: Path) -> None:
    near = Attempt(lift_context(), lift_candidate("standard_0"), make_outcome())
    far = Attempt(lift_context(rel_x=0.15), lift_candidate("standard_0"), make_outcome())
    store = build(tmp_path / "memory.db", [far, *[near] * 20, far])
    assert ids(store.search(key(near), limit=5, cutoff=ALL)) == [2, 3, 4, 5, 6]
    assert ids(store.search(key(near), limit=22, cutoff=ALL)) == [*range(2, 22), 1, 22]


@pytest.mark.parametrize("order", [("standard_1", "standard_2"), ("standard_2", "standard_1")])
def test_equally_distant_keys_order_by_decision_id(tmp_path: Path, order: tuple[str, str]) -> None:
    """Approach heights 0.08 and 0.12 seen from 0.10: both are sqrt(0.2² / 9) = 1/15 away.

    Unrounded, the two distances differ in the last bit, so one of the two insertion orders would
    return the later record first.
    """
    attempts = [Attempt(lift_context(), lift_candidate(name), make_outcome()) for name in order]
    assert {a.candidate.params["approach_height_m"] for a in attempts} == {0.08, 0.12}
    store = build(tmp_path / "memory.db", attempts)
    query = key(Attempt(lift_context(), lift_candidate("standard_0"), make_outcome()))
    found = store.search(query, limit=2, cutoff=ALL)
    assert ids(found) == ids(store.lookup(query, [2, 1], cutoff=ALL)) == [1, 2]
    assert found[0].distance == found[1].distance == pytest.approx(1 / 15, abs=1e-12)
    assert ids(store.search(query, limit=1, cutoff=ALL)) == [1]


def test_another_run_in_the_same_file_is_never_returned(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    same = Attempt(lift_context(), lift_candidate("standard_0"), make_outcome())
    other = EpisodicMemory.open(path, dataclasses.replace(CONFIG, run_id="other"))
    mine = EpisodicMemory.open(path, CONFIG)
    assert fill(other, [same] * 3) == [1, 2, 3]
    assert fill(mine, [same] * 2) == [4, 5]
    assert fill(other, [same]) == [6]
    store = SqliteStore(path, CONFIG)
    assert ids(store.search(key(same), limit=16, cutoff=ALL)) == [4, 5]
    assert ids(store.lookup(key(same), [1, 4, 6], cutoff=ALL)) == [4]
    assert store.latest_decision_id() == 5
    assert mine.rerank(same.context, lift_candidates()).as_of_decision_id == 5


def test_later_records_are_cut_off(tmp_path: Path) -> None:
    same = Attempt(lift_context(), lift_candidate("standard_0"), make_outcome())
    store = build(tmp_path / "memory.db", [same] * 6)
    assert ids(store.search(key(same), limit=16, cutoff=4)) == [1, 2, 3, 4]  # inclusive
    assert store.search(key(same), limit=16, cutoff=0) == ()


def test_a_row_becomes_visible_only_when_committed(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    same = Attempt(lift_context(), lift_candidate("standard_0"), make_outcome())
    store = build(path, [same] * 2)
    columns = list(rows(path, "SELECT * FROM decisions")[0])
    values = {"decision_id": "3", "attempt_index": "2"}
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute(
        f"INSERT INTO decisions ({', '.join(columns)}) "
        f"SELECT {', '.join(values.get(c, c) for c in columns)} "
        "FROM decisions WHERE decision_id = 2"
    )
    for reader in (store, SqliteStore(path, CONFIG)):
        assert ids(reader.search(key(same), limit=16, cutoff=ALL)) == [1, 2]
        assert reader.lookup(key(same), [3], cutoff=ALL) == ()
        assert reader.latest_decision_id() == 2
    writer.execute("COMMIT")
    writer.close()
    assert ids(store.search(key(same), limit=16, cutoff=ALL)) == [1, 2, 3]


def test_created_at_has_no_effect(tmp_path: Path) -> None:
    """No recency term. Reversed timestamps, centuries apart, give the same ranking."""
    path, config = tmp_path / "memory.db", make_config("graph", bandwidth=1.0)
    memory = EpisodicMemory.open(path, config)
    fill(memory, random_attempts(5, 40))
    before = memory.rerank(lift_context(), lift_candidates())
    assert before.evidence_ids
    execute(
        path,
        "UPDATE decisions SET created_at = (2900 - decision_id * 10) || '-01-01T00:00:00+00:00'",
    )
    assert EpisodicMemory.open(path, config).rerank(lift_context(), lift_candidates()) == before


def test_glossy_fast_query_finds_glossy_fast_failures_first(tmp_path: Path) -> None:
    """The matte successes share the query's pose exactly; the slips do not.

    Matte is at d² = 2 (finish) and glossy cautious at d² = 2.1 (family and speed). The slips are at
    most 0.1 m away in x and y: d² = 0.5 * 0.25² * 2 = 0.0625.
    """
    fast, cautious = lift_candidate("standard_0"), lift_candidate("cautious_0")
    slip = make_outcome("slip_during_lift")
    attempts = [
        *[Attempt(lift_context("matte"), fast, make_outcome())] * 6,
        *[Attempt(lift_context("glossy"), cautious, make_outcome())] * 6,
        *[
            Attempt(lift_context("glossy", rel_x=0.02 + d, rel_y=-0.03 + d), fast, slip)
            for d in (0.1, 0.05, -0.06, 0.02)
        ],
    ]
    store = build(tmp_path / "memory.db", attempts)
    query = Attempt(lift_context("glossy"), fast, slip)
    found = store.search(key(query), limit=16, cutoff=ALL, action_family=None)
    assert ids(found[:4]) == [16, 14, 15, 13]
    assert not any(neighbor.succeeded for neighbor in found[:4])
    assert ids(found[4:10]) == [1, 2, 3, 4, 5, 6]
    assert found[3].distance ** 2 == pytest.approx(0.0625)
    assert found[4].distance ** 2 == pytest.approx(2.0)
