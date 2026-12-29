"""Checklist 4.5: flat and graph evidence obey one shared budget, and the audit shows it.

Contract: the per-candidate algorithm in the unpublished M4 specification. Expected evidence comes
from `reference_evidence` in memory_helpers, which shares no library code.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from memory_helpers import (
    MEMORY_VARIANTS,
    Attempt,
    calibration_attempts,
    fill,
    lift_candidate,
    lift_candidates,
    lift_context,
    make_config,
    make_outcome,
    random_attempts,
    reference_evidence,
    reference_facts,
    rows,
)

from episodic_memory import EpisodicMemory
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.core.evidence import build_evidence
from episodic_memory.core.types import Evidence
from episodic_memory.storage.sqlite_store import SqliteStore

ENCODER = FeatureEncoder(LIFT_FEATURE_SCHEMA)
STORE_CONFIG = make_config("graph")


def build(path: Path, attempts: Sequence[Attempt]) -> SqliteStore:
    fill(EpisodicMemory.open(path, STORE_CONFIG), attempts)
    return SqliteStore(path, STORE_CONFIG)


def gather(
    store: SqliteStore, query: Attempt, variant: str, cutoff: int = 10**6, **changes: Any
) -> Evidence:
    """All modes read the same store, so only the evidence mode differs."""
    return build_evidence(
        ENCODER.encode(query.context, query.candidate),
        query.context,
        query.candidate,
        cutoff=cutoff,
        vectors=store,
        graph=store,
        config=make_config(variant, **changes),
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_budget_and_contents_on_random_stores(tmp_path: Path, seed: int) -> None:
    attempts = random_attempts(seed, 70)
    path = tmp_path / "memory.db"
    store = build(path, attempts)
    stored = dict(enumerate(attempts, start=1))
    edges = {
        (row["source_node_id"], row["relation"], row["target_node_id"])
        for row in rows(path, "SELECT * FROM graph_edges")
    }
    capped = fills_differ = False
    for query in random_attempts(seed + 50, 6) + attempts[-2:]:
        family = query.candidate.action_family
        for bandwidth in (0.5, 1.5):
            found = {v: gather(store, query, v, bandwidth=bandwidth) for v in MEMORY_VARIANTS}
            for variant, evidence in found.items():
                ids = [r.decision_id for r in evidence.records]
                weights = [r.weight for r in evidence.records]
                assert len(ids) == len(set(ids)) <= 16
                assert evidence.total_weight == math.fsum(weights) <= 8.0 + 1e-9
                assert all(0.0 <= weight <= 1.0 for weight in weights)
                assert all(stored[i].candidate.action_family == family for i in ids)

                expected = reference_evidence(
                    stored, query.context, query.candidate, variant, bandwidth
                )
                assert [(r.decision_id, r.hops) for r in evidence.records] == [
                    (e.decision_id, e.hops) for e in expected
                ]
                assert weights == pytest.approx([e.weight for e in expected], abs=1e-12)
                assert [r.distance for r in evidence.records] == pytest.approx(
                    [e.distance for e in expected], abs=1e-9
                )
                assert [(r.succeeded, r.return_value) for r in evidence.records] == [
                    (stored[i].outcome.label == "success", stored[i].outcome.return_value)
                    for i in ids
                ]
                capped |= sum(weights) > 8.0 - 1e-9
                assert (*evidence.retrieved_ids, *evidence.expanded_ids) == tuple(ids)

            seeds = found["flat"].retrieved_ids
            assert len(seeds) == 8
            assert found["graph"].retrieved_ids == seeds == found["vector"].retrieved_ids[:8]
            assert len(found["graph"].expanded_ids) == 8
            fills_differ |= found["flat"].expanded_ids != found["graph"].expanded_ids

            for variant in ("vector", "flat"):
                assert not any(record.paths for record in found[variant].records)
            for record in found["graph"].records:
                assert record.hops == (2 if record.decision_id not in seeds else 0)
                if record.hops == 0:
                    assert record.paths == ()
                    continue
                # Every link the record shares with a seed is logged, and each is a stored edge.
                facts = reference_facts(stored[record.decision_id])
                assert {(p.relation, p.node_id, p.seed_ids) for p in record.paths} == {
                    (relation, node, linked)
                    for relation, node in facts
                    if (
                        linked := tuple(
                            s
                            for s in sorted(seeds)
                            if (relation, node) in reference_facts(stored[s])
                        )
                    )
                }
                for path_ in record.paths:
                    assert path_.decision_id == record.decision_id
                    for end in (record.decision_id, *path_.seed_ids):
                        assert (f"Decision:{end}", path_.relation, path_.node_id) in edges
            assert found["graph"].graph_paths == tuple(
                p for record in found["graph"].records for p in record.paths
            )
    assert capped, "no case reached the cap"
    assert fills_differ, "graph and flat never differed, so their order was not tested"


def test_filled_weight_and_cap_by_hand(tmp_path: Path) -> None:
    """Twenty identical records at distance 0, so every similarity is 1.

    Vector: 16 * 1 = 16, scaled by 1/2. Flat and graph: 8 * 1 + 8 * 0.25 = 10, scaled by 0.8, so
    seeds weigh 0.8 and fills 0.2.
    """
    same = Attempt(lift_context(), lift_candidate("standard_0"), make_outcome())
    store = build(tmp_path / "memory.db", [same] * 20)
    vector = gather(store, same, "vector")
    assert [r.weight for r in vector.records] == pytest.approx([0.5] * 16)
    assert vector.retrieved_ids == tuple(range(1, 17)) and vector.expanded_ids == ()
    for variant in ("flat", "graph"):
        evidence = gather(store, same, variant)
        assert [r.weight for r in evidence.records] == pytest.approx([0.8] * 8 + [0.2] * 8)
        assert [r.hops for r in evidence.records] == [0] * 8 + [2] * 8
        assert evidence.expanded_ids == tuple(range(9, 17))
        assert evidence.total_weight == pytest.approx(8.0)


def test_below_the_cap_weights_are_not_scaled(tmp_path: Path) -> None:
    """Gripper widths 0.08 and 0.04: d² = 0.25 * 0.5² = 0.0625, at h = 0.5 w = exp(-0.125)."""
    fast = lift_candidate("standard_0")
    attempts = [
        Attempt(lift_context(), fast, make_outcome()),
        Attempt(lift_context(width=0.04), fast, make_outcome()),
    ]
    store = build(tmp_path / "memory.db", attempts)
    for variant in MEMORY_VARIANTS:
        evidence = gather(store, attempts[0], variant)
        assert [r.weight for r in evidence.records] == pytest.approx([1.0, math.exp(-0.125)])


def test_graph_order_follows_path_count_not_distance(tmp_path: Path) -> None:
    """Eight matte successes are the seeds. Per seed, a matte success shares 4 links (path count 32)
    and a nearer matte slip shares 3 (24). Flat takes the slip first, graph the success.
    """
    fast = lift_candidate("standard_0")
    slip = make_outcome("slip_during_lift")
    attempts = [
        *[Attempt(lift_context(), fast, make_outcome())] * 8,
        Attempt(lift_context(width=0.06), fast, slip),
        Attempt(lift_context(width=0.04), fast, make_outcome()),
        Attempt(lift_context("glossy"), fast, make_outcome()),  # 3 links too, but further away
    ]
    store = build(tmp_path / "memory.db", attempts)
    graph, flat = gather(store, attempts[0], "graph"), gather(store, attempts[0], "flat")
    assert graph.retrieved_ids == flat.retrieved_ids == tuple(range(1, 9))
    assert graph.expanded_ids == (10, 9, 11)
    assert flat.expanded_ids == (9, 10)  # a glossy record does not match the query's finish
    # 8 similarities of 1, plus the fill at 0.25: path count changes the order, not the weight.
    scale = 8 / (8 + 0.25 * (math.exp(-0.125) + math.exp(-0.03125) + math.exp(-4)))
    assert graph.records[8].weight == pytest.approx(0.25 * math.exp(-0.125) * scale)
    assert graph.records[9].weight == pytest.approx(0.25 * math.exp(-0.03125) * scale)


@pytest.mark.parametrize("successes", [8, 6])
def test_a_shared_failure_counts_once_per_seed(tmp_path: Path, successes: int) -> None:
    """Seeds 1 to 8 are 3 slips and 5 successes. All records share finish, cube and family.

    Path count of a success: 3 * 8 + 5 = 29. Of a slip: 3 * 8 + 3 = 27. So successes fill first,
    though every slip is nearer. Counting the Outcome and FailureType links separately would give
    a slip 3 * 8 + 3 * 2 = 30, and the fill would be 8 slips.
    """
    fast = lift_candidate("standard_0")
    slip = make_outcome("slip_during_lift")
    attempts = [
        *[Attempt(lift_context(), fast, slip)] * 3,
        *[Attempt(lift_context(), fast, make_outcome())] * 5,
        *[Attempt(lift_context(width=0.06), fast, slip)] * 8,  # 9 to 16
        *[Attempt(lift_context(width=0.04), fast, make_outcome())] * successes,  # from 17
    ]
    store = build(tmp_path / "memory.db", attempts)
    graph, flat = gather(store, attempts[0], "graph"), gather(store, attempts[0], "flat")
    assert graph.retrieved_ids == flat.retrieved_ids == tuple(range(1, 9))
    assert flat.expanded_ids == tuple(range(9, 17))  # flat goes by distance
    filled = (*range(17, 17 + successes), *range(9, 17))[:8]
    assert graph.expanded_ids == filled

    # Both links of a slip are still logged, although they count as one.
    everyone, slips, won = tuple(range(1, 9)), (1, 2, 3), (4, 5, 6, 7, 8)
    shared = {
        ("HAS_CONTEXT", "ContextCue:MatteCube", everyone),
        ("ON_OBJECT", "ObjectType:Cube", everyone),
        ("USED_ACTION", "ActionFamily:StandardGrasp", everyone),
    }
    slipped = {
        ("HAD_OUTCOME", "Outcome:SlipDuringLift", slips),
        ("FAILED_WITH", "FailureType:SlipDuringLift", slips),
    }
    for record in graph.records[8:]:
        links = [(p.relation, p.node_id, p.seed_ids) for p in record.paths]
        own = {("HAD_OUTCOME", "Outcome:Success", won)} if record.succeeded else slipped
        assert len(links) == len(set(links)) and set(links) == shared | own


@pytest.mark.parametrize("variant", ["flat", "graph"])
def test_the_fill_never_exceeds_a_smaller_budget(tmp_path: Path, variant: str) -> None:
    same = Attempt(lift_context(), lift_candidate("standard_0"), make_outcome())
    store = build(tmp_path / "memory.db", [same] * 20)
    ten = gather(store, same, variant, max_evidence_records=10)
    assert (len(ten.retrieved_ids), len(ten.expanded_ids)) == (8, 2)
    full = gather(store, same, variant, seed_records=16)
    assert (len(full.retrieved_ids), len(full.expanded_ids)) == (16, 0)
    assert gather(store, same, variant, evidence_weight_cap=4.0).total_weight == pytest.approx(4.0)


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_the_cutoff_covers_the_fill(tmp_path: Path, variant: str) -> None:
    same = Attempt(lift_context(), lift_candidate("standard_0"), make_outcome())
    store = build(tmp_path / "memory.db", [same] * 20)
    evidence = gather(store, same, variant, cutoff=11)
    assert [r.decision_id for r in evidence.records] == list(range(1, 12))


class NoStore:
    """Any call fails, so base and finish_rule must not look anything up."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"store method {name} was used")


@pytest.mark.parametrize("variant", ["base", "finish_rule"])
def test_variants_without_memory_call_no_store(variant: str) -> None:
    query = Attempt(lift_context(), lift_candidate("standard_0"), make_outcome())
    assert gather(NoStore(), query, variant) == Evidence(())  # type: ignore[arg-type]


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_audit_holds_each_candidates_counts_weights_and_paths(tmp_path: Path, variant: str) -> None:
    path = tmp_path / "memory.db"
    memory = EpisodicMemory.open(path, make_config(variant, bandwidth=1.5))
    fill(memory, calibration_attempts() + random_attempts(9, 20))
    ranked = memory.rerank(lift_context("glossy"), lift_candidates())
    decision_id = memory.record(ranked, make_outcome(), {"height_m": ENCODER.weights})
    audit = rows(path, "SELECT * FROM audit_entries WHERE decision_id = ?", [decision_id])[0]
    retrieved = json.loads(audit["retrieved_decision_ids_json"])
    expanded = json.loads(audit["expanded_decision_ids_json"])
    paths = json.loads(audit["graph_paths_json"])
    scores = {
        s["candidate_id"]: s for s in json.loads(audit["candidate_scores_json"])["candidates"]
    }
    assert set(retrieved) == set(expanded) == set(paths) == set(scores)
    assert set(scores) == {c.candidate_id for c in lift_candidates()}
    for scored in ranked.candidates:
        name, evidence = scored.candidate.candidate_id, scored.evidence
        row = scores[name]
        assert row["retrieved_count"] == len(retrieved[name]) == len(evidence.retrieved_ids) > 0
        assert row["expanded_count"] == len(expanded[name]) == len(evidence.expanded_ids)
        assert row["evidence_count"] == row["retrieved_count"] + row["expanded_count"] <= 16
        assert row["evidence_weight"] == evidence.total_weight <= 8.0 + 1e-9
        assert retrieved[name] == list(evidence.retrieved_ids)
        assert expanded[name] == list(evidence.expanded_ids)
        assert row["evidence"] == [
            {
                "decision_id": r.decision_id,
                "distance": r.distance,
                "weight": r.weight,
                "hops": r.hops,
            }
            for r in evidence.records
        ]
        assert paths[name] == [
            {
                "decision_id": p.decision_id,
                "relation": p.relation,
                "node_id": p.node_id,
                "seed_ids": list(p.seed_ids),
            }
            for p in evidence.graph_paths
        ]
        assert bool(paths[name]) is (variant == "graph" and bool(expanded[name]))
    selected = scores[ranked.selected_candidate_id]
    assert audit["evidence_count"] == selected["evidence_count"]
    assert audit["evidence_weight_total"] == selected["evidence_weight"]
