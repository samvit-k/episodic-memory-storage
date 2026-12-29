"""Evidence for one candidate, under a budget that is the same in every memory mode."""

import math
from collections import defaultdict
from dataclasses import replace
from typing import Final

from episodic_memory.core.config import MemoryConfig, used_categories
from episodic_memory.core.interfaces import GraphStore, VectorStore
from episodic_memory.core.types import (
    Candidate,
    Context,
    Evidence,
    EvidenceRecord,
    FloatArray,
    GraphPath,
    Neighbor,
)

_FILL_HOPS: Final = 2


def build_evidence(
    query: FloatArray,
    context: Context,
    candidate: Candidate,
    *,
    cutoff: int,
    vectors: VectorStore,
    graph: GraphStore,
    config: MemoryConfig,
) -> Evidence:
    """Collect and weigh past attempts of the candidate's own action family.

    Vector mode takes the nearest records. Flat and graph modes take the same, smaller set of
    nearest records and fill the rest of the budget by metadata match or by graph expansion. A
    category of weight 0 takes no part in the match.
    """
    if config.bandwidth is None:  # exactly the variants without memory, see MemoryConfig
        return Evidence(())
    family = candidate.action_family
    fills = config.variant != "vector"
    retrieved = vectors.search(
        query,
        limit=config.seed_records if fills else config.max_evidence_records,
        cutoff=cutoff,
        action_family=family,
    )
    retrieved_ids = tuple(neighbor.decision_id for neighbor in retrieved)
    fill_limit = config.max_evidence_records - config.seed_records

    filled: tuple[Neighbor, ...] = ()
    paths: dict[int, tuple[GraphPath, ...]] = {}
    if fills and retrieved and fill_limit:
        if config.variant == "flat":
            used = used_categories(config.feature_schema)
            filled = vectors.search(
                query,
                limit=fill_limit,
                cutoff=cutoff,
                action_family=family,
                match={k: v for k, v in context.categorical.items() if k in used},
                exclude=retrieved_ids,
            )
        else:
            paths = _paths_by_decision(graph.expand(retrieved_ids, cutoff=cutoff))
            reached = vectors.lookup(query, tuple(paths), cutoff=cutoff)
            same_family = [n for n in reached if n.action_family == family]
            same_family.sort(
                key=lambda n: (-_path_count(paths[n.decision_id]), n.distance, n.decision_id)
            )
            filled = tuple(same_family[:fill_limit])

    records = [_weigh(n, 0, (), config.bandwidth, config.path_decay) for n in retrieved]
    records += [
        _weigh(n, _FILL_HOPS, paths.get(n.decision_id, ()), config.bandwidth, config.path_decay)
        for n in filled
    ]
    return _capped(Evidence(tuple(records)), config.evidence_weight_cap)


def _weigh(
    neighbor: Neighbor, hops: int, paths: tuple[GraphPath, ...], bandwidth: float, decay: float
) -> EvidenceRecord:
    scaled = neighbor.distance / bandwidth
    similarity = math.exp(-0.5 * scaled * scaled)
    return EvidenceRecord(
        decision_id=neighbor.decision_id,
        distance=neighbor.distance,
        hops=hops,
        weight=similarity * decay**hops,
        succeeded=neighbor.succeeded,
        return_value=neighbor.return_value,
        paths=paths,
    )


def _capped(evidence: Evidence, cap: float) -> Evidence:
    total = evidence.total_weight
    if total <= cap:
        return evidence
    scale = cap / total
    return Evidence(tuple(replace(r, weight=r.weight * scale) for r in evidence.records))


def _paths_by_decision(paths: tuple[GraphPath, ...]) -> dict[int, tuple[GraphPath, ...]]:
    grouped: defaultdict[int, list[GraphPath]] = defaultdict(list)
    for path in paths:
        grouped[path.decision_id].append(path)
    return {decision_id: tuple(found) for decision_id, found in grouped.items()}


def _path_count(paths: tuple[GraphPath, ...]) -> int:
    """Distinct pairs of a seed and a node name.

    A failure's Outcome and FailureType nodes share a name and state one fact, so they count once.
    """
    return len({(seed, path.node_id.partition(":")[2]) for path in paths for seed in path.seed_ids})
