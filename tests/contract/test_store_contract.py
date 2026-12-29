"""Checklist 4.3: behaviour every VectorStore and GraphStore must have.

Tests use only the two Protocols of core/interfaces.py. To check another adapter, add a factory
that stores the given attempts and returns its two stores.
"""

from collections.abc import Callable, Collection, Sequence
from pathlib import Path

import pytest
from memory_helpers import (
    Attempt,
    fill,
    lift_candidate,
    lift_context,
    make_config,
    make_outcome,
    random_attempts,
    reference_facts,
    reference_neighbors,
)

from episodic_memory import EpisodicMemory
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.core.interfaces import GraphStore, VectorStore
from episodic_memory.core.types import FloatArray, GraphPath, Neighbor
from episodic_memory.storage.sqlite_store import SqliteStore

# Stores (run ID, attempt) pairs with decision IDs 1, 2, ... and returns the stores of run "run".
Factory = Callable[[Sequence[tuple[str, Attempt]]], tuple[VectorStore, GraphStore]]
ALL = 10**6


def sqlite_factory(directory: Path) -> Factory:
    def build(attempts: Sequence[tuple[str, Attempt]]) -> tuple[VectorStore, GraphStore]:
        path = directory / "memory.db"
        memories = {
            run: EpisodicMemory.open(path, make_config("graph", run_id=run))
            for run in ("run", "other")
        }
        for expected_id, (run, attempt) in enumerate(attempts, start=1):
            assert fill(memories[run], [attempt]) == [expected_id]
        store = SqliteStore(path, make_config("graph"))
        return store, store

    return build


@pytest.fixture(params=[sqlite_factory], ids=["sqlite"])
def factory(request: pytest.FixtureRequest, tmp_path: Path) -> Factory:
    built: Factory = request.param(tmp_path)
    return built


def key(attempt: Attempt) -> FloatArray:
    return FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(attempt.context, attempt.candidate)


def ids(neighbors: Sequence[Neighbor]) -> list[int]:
    return [neighbor.decision_id for neighbor in neighbors]


ATTEMPTS = random_attempts(21, 40, ("standard", "offset", "cautious"))
# Every fifth record belongs to another run. It shares graph nodes with ours.
MIXED = [("other" if i % 5 == 0 else "run", a) for i, a in enumerate(ATTEMPTS, start=1)]
MINE = {i: a for i, (run, a) in enumerate(MIXED, start=1) if run == "run"}
QUERY = ATTEMPTS[17]


def expected_ids(keep: Callable[[int, Attempt], bool]) -> list[int]:
    kept = {i: a for i, a in MINE.items() if keep(i, a)}
    return [i for _, i in reference_neighbors(kept, QUERY.context, QUERY.candidate)]


def test_empty_store(factory: Factory) -> None:
    vectors, graph = factory([])
    assert vectors.search(key(QUERY), limit=8, cutoff=ALL) == ()
    assert vectors.lookup(key(QUERY), [1, 2], cutoff=ALL) == ()
    assert graph.expand([1, 2], cutoff=ALL) == ()


def test_search_order_limit_cutoff_and_filters(factory: Factory) -> None:
    vectors, _ = factory(MIXED)
    query = key(QUERY)

    everything = vectors.search(query, limit=100, cutoff=ALL)
    assert ids(everything) == expected_ids(lambda i, a: True)
    order = [(n.distance, n.decision_id) for n in everything]
    assert order == sorted(order)
    assert vectors.search(query, limit=1, cutoff=ALL) == everything[:1]
    assert vectors.search(query, limit=9, cutoff=ALL) == everything[:9]

    # The cutoff includes its own ID. 12 is one of ours.
    assert ids(vectors.search(query, limit=100, cutoff=12)) == expected_ids(lambda i, a: i <= 12)

    def family(attempt: Attempt) -> str:
        return attempt.candidate.action_family

    def finish(attempt: Attempt) -> str:
        return attempt.context.categorical["finish"]

    cautious = vectors.search(query, limit=100, cutoff=ALL, action_family="cautious")
    assert ids(cautious) == expected_ids(lambda i, a: family(a) == "cautious")
    assert {n.action_family for n in cautious} == {"cautious"}
    assert vectors.search(query, limit=100, cutoff=ALL, action_family="yaw") == ()

    glossy = vectors.search(query, limit=100, cutoff=ALL, match={"finish": "glossy"})
    assert ids(glossy) == expected_ids(lambda i, a: finish(a) == "glossy")

    # Filters apply before the limit, or the result would come up short.
    excluded = ids(everything[:6])
    combined = vectors.search(
        query,
        limit=4,
        cutoff=33,
        action_family="offset",
        match={"finish": "matte"},
        exclude=excluded,
    )
    assert len(combined) == 4
    assert (
        ids(combined)
        == expected_ids(
            lambda i, a: (
                i <= 33 and family(a) == "offset" and finish(a) == "matte" and i not in excluded
            )
        )[:4]
    )


def test_lookup_omits_what_the_run_may_not_see(factory: Factory) -> None:
    vectors, _ = factory(MIXED)
    query = key(QUERY)
    # 5 and 10 are in the other run, 31 is past the cutoff and 999 does not exist.
    wanted = [999, 31, 30, 5, 21, 10, 3, 24]
    found = vectors.lookup(query, wanted, cutoff=30)
    assert ids(found) == expected_ids(lambda i, a: i in {21, 3, 24})
    searched = {n.decision_id: n for n in vectors.search(query, limit=100, cutoff=ALL)}
    assert all(neighbor == searched[neighbor.decision_id] for neighbor in found)
    assert vectors.lookup(query, [], cutoff=ALL) == ()


def expected_paths(seeds: Collection[int], cutoff: int) -> list[GraphPath]:
    paths = []
    for decision_id, attempt in MINE.items():
        if decision_id in seeds or decision_id > cutoff:
            continue
        for relation, node_id in sorted(reference_facts(attempt)):
            linked = tuple(
                s for s in sorted(seeds) if (relation, node_id) in reference_facts(MINE[s])
            )
            if linked:
                paths.append(GraphPath(decision_id, relation, node_id, linked))
    return sorted(paths, key=lambda p: (p.decision_id, p.relation, p.node_id))


def test_expand_returns_one_path_per_decision_relation_and_node(factory: Factory) -> None:
    _, graph = factory(MIXED)
    seeds = [13, 2, 7]
    for cutoff in (ALL, 22):
        actual = graph.expand(seeds, cutoff=cutoff)
        assert list(actual) == expected_paths(seeds, cutoff)
    assert graph.expand(set(seeds), cutoff=ALL) == graph.expand(seeds, cutoff=ALL)
    reached = {path.decision_id for path in graph.expand(seeds, cutoff=ALL)}
    assert reached == set(MINE) - set(seeds)  # the shared Cube links them all, but no other run
    assert graph.expand([], cutoff=ALL) == ()


def test_expand_by_hand(factory: Factory) -> None:
    """Seed 1 is a glossy fast slip. Record 2 shares everything, record 3 only the cube.

    A slip shares its label through both Outcome and FailureType, which are separate nodes.
    """
    glossy, matte = lift_context("glossy"), lift_context("matte")
    slip = Attempt(glossy, lift_candidate("standard_0"), make_outcome("slip_during_lift"))
    success = Attempt(matte, lift_candidate("cautious_0"), make_outcome())
    _, graph = factory([("run", slip), ("run", slip), ("run", success)])
    assert graph.expand([1], cutoff=ALL) == (
        GraphPath(2, "FAILED_WITH", "FailureType:SlipDuringLift", (1,)),
        GraphPath(2, "HAD_OUTCOME", "Outcome:SlipDuringLift", (1,)),
        GraphPath(2, "HAS_CONTEXT", "ContextCue:GlossyCube", (1,)),
        GraphPath(2, "ON_OBJECT", "ObjectType:Cube", (1,)),
        GraphPath(2, "USED_ACTION", "ActionFamily:StandardGrasp", (1,)),
        GraphPath(3, "ON_OBJECT", "ObjectType:Cube", (1,)),
    )
