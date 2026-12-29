"""Store interfaces. An implementation is bound to one run, or to the runs of a frozen store.

Cutoffs are inclusive: a call sees only committed records of those runs with
`decision_id <= cutoff`.
"""

from collections.abc import Collection, Mapping
from typing import Protocol

from episodic_memory.core.types import FloatArray, GraphPath, Neighbor


class VectorStore(Protocol):
    """Exact nearest-neighbour search over stored keys, ordered by distance then decision ID."""

    def search(
        self,
        query: FloatArray,
        *,
        limit: int,
        cutoff: int,
        action_family: str | None = None,
        match: Mapping[str, str] | None = None,
        exclude: Collection[int] = (),
    ) -> tuple[Neighbor, ...]:
        """The nearest records. `match` compares with the stored `Context.categorical`."""
        ...

    def lookup(
        self, query: FloatArray, decision_ids: Collection[int], *, cutoff: int
    ) -> tuple[Neighbor, ...]:
        """The given records with their distances. IDs the call may not see are omitted."""
        ...


class GraphStore(Protocol):
    """Bounded expansion over the decision graph."""

    def expand(self, seed_ids: Collection[int], *, cutoff: int) -> tuple[GraphPath, ...]:
        """Decisions that share a node with a seed, which is two hops away.

        Returns one path per reached decision, relation and node, in that order, without the seeds.
        """
        ...


class EvidenceStore(VectorStore, GraphStore, Protocol):
    """Everything a rerank reads."""

    def latest_decision_id(self) -> int:
        """The last committed decision, 0 if there is none."""
        ...
