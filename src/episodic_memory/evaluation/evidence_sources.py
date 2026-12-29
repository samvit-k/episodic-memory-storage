"""Evidence stores that change what a rerank reads: leave one out, and shuffled outcomes."""

from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from episodic_memory.core.errors import StorageError
from episodic_memory.core.interfaces import EvidenceStore
from episodic_memory.core.types import FloatArray, GraphPath, Neighbor

_SHUFFLE_STREAM: Final = 20  # M3 used 1, calibration and poses use 10 to 12


def shuffled_donors(seed: int, count: int) -> NDArray[np.int64]:
    """A permutation of decision IDs 1 to `count`. Entry i is the donor of decision i + 1."""
    return np.random.default_rng([seed, _SHUFFLE_STREAM, count]).permutation(count) + 1


class ShuffledOutcomes:
    """The real neighbours with the outcomes of other records.

    The outcomes are permuted among all records up to the cutoff, whose IDs must be 1 to the
    cutoff. The database keeps the true ones, and graph expansion follows the true links.
    """

    def __init__(self, store: EvidenceStore, seed: int) -> None:
        self._store = store
        self._seed = seed

    def latest_decision_id(self) -> int:
        return self._store.latest_decision_id()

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
        found = self._store.search(
            query,
            limit=limit,
            cutoff=cutoff,
            action_family=action_family,
            match=match,
            exclude=exclude,
        )
        return self._shuffled(query, found, cutoff)

    def lookup(
        self, query: FloatArray, decision_ids: Collection[int], *, cutoff: int
    ) -> tuple[Neighbor, ...]:
        found = self._store.lookup(query, decision_ids, cutoff=cutoff)
        return self._shuffled(query, found, cutoff)

    def expand(self, seed_ids: Collection[int], *, cutoff: int) -> tuple[GraphPath, ...]:
        return self._store.expand(seed_ids, cutoff=cutoff)

    def _shuffled(
        self, query: FloatArray, found: tuple[Neighbor, ...], cutoff: int
    ) -> tuple[Neighbor, ...]:
        permutation = shuffled_donors(self._seed, cutoff)
        donor_of = {n.decision_id: int(permutation[n.decision_id - 1]) for n in found}
        donors = {
            donor.decision_id: donor
            for donor in self._store.lookup(query, tuple(donor_of.values()), cutoff=cutoff)
        }
        missing = sorted(set(donor_of.values()) - set(donors))
        if missing:
            raise StorageError(f"decisions {missing} are missing, so outcomes cannot be shuffled")
        return tuple(
            replace(
                neighbor,
                succeeded=donors[donor_of[neighbor.decision_id]].succeeded,
                return_value=donors[donor_of[neighbor.decision_id]].return_value,
            )
            for neighbor in found
        )


class LeaveOneOut:
    """A store without one of its decisions."""

    def __init__(self, store: EvidenceStore, excluded: int) -> None:
        self._store = store
        self._excluded = excluded

    def latest_decision_id(self) -> int:
        return self._store.latest_decision_id()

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
        return self._store.search(
            query,
            limit=limit,
            cutoff=cutoff,
            action_family=action_family,
            match=match,
            exclude=(*exclude, self._excluded),
        )

    def lookup(
        self, query: FloatArray, decision_ids: Collection[int], *, cutoff: int
    ) -> tuple[Neighbor, ...]:
        return self._store.lookup(query, self._kept(decision_ids), cutoff=cutoff)

    def expand(self, seed_ids: Collection[int], *, cutoff: int) -> tuple[GraphPath, ...]:
        paths = self._store.expand(self._kept(seed_ids), cutoff=cutoff)
        return tuple(path for path in paths if path.decision_id != self._excluded)

    def _kept(self, decision_ids: Collection[int]) -> tuple[int, ...]:
        return tuple(i for i in decision_ids if i != self._excluded)
