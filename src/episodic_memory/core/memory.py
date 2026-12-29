"""The public API: open a memory, rerank candidates with it, and record what happened."""

import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from episodic_memory.core.config import MemoryConfig
from episodic_memory.core.critic import decide, score_candidate
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.core.errors import ConfigMismatchError, SelectionError, ValidationError
from episodic_memory.core.evidence import build_evidence
from episodic_memory.core.interfaces import EvidenceStore
from episodic_memory.core.types import (
    Candidate,
    Context,
    DecisionRecord,
    EvalMetadata,
    Outcome,
    RankedCandidates,
    SelectorSource,
    Trajectory,
)
from episodic_memory.storage.sqlite_store import SqliteStore


class EpisodicMemory:
    """Reranks candidate actions using the executed attempts of one run.

    Create it with `EpisodicMemory.open`.
    """

    def __init__(
        self,
        store: SqliteStore,
        config: MemoryConfig,
        *,
        evidence_store: EvidenceStore | None = None,
    ) -> None:
        """`evidence_store` replaces the run's own records as evidence."""
        self._store = store
        self._source: EvidenceStore = store if evidence_store is None else evidence_store
        self._config = config
        self._config_hash = config.config_hash
        self._encoder = FeatureEncoder(config.feature_schema)

    @classmethod
    def open(cls, path: str | Path, config: MemoryConfig) -> "EpisodicMemory":
        """Open or create the database, and start or resume the config's run.

        Raises:
            SchemaMismatchError: if the database or the run uses another schema.
            ConfigMismatchError: if the run exists with another config.
            StorageError: if the file cannot be opened.
        """
        return cls(SqliteStore(Path(path), config), config)

    def rerank(self, context: Context, candidates: Sequence[Candidate]) -> RankedCandidates:
        """Score every candidate from committed records and select one. Writes nothing.

        Raises:
            ValidationError: if the context or the candidate set is invalid.
            SchemaMismatchError: if a stored key does not fit the feature schema.
            StorageError: if the database cannot be read.
        """
        started = time.perf_counter()
        _check_candidates(candidates)
        queries = [self._encoder.encode(context, candidate) for candidate in candidates]
        # Read first, so that a record committed in between makes this ranking stale.
        as_of = self._store.latest_decision_id()
        cutoff = as_of if self._source is self._store else self._source.latest_decision_id()
        scored = [
            score_candidate(
                candidate,
                build_evidence(
                    query,
                    context,
                    candidate,
                    cutoff=cutoff,
                    vectors=self._source,
                    graph=self._source,
                    config=self._config,
                ),
                self._config,
            )
            for candidate, query in zip(candidates, queries, strict=True)
        ]
        scored.sort(key=lambda s: (-s.final_score, s.candidate.base_rank))
        decision = decide(scored, self._config)
        return RankedCandidates(
            context=context,
            candidates=tuple(scored),
            base_candidate_id=decision.base_candidate_id,
            selected_candidate_id=decision.selected_candidate_id,
            override=decision.override,
            fallback_reason=decision.fallback_reason,
            support=decision.support,
            margin=decision.margin,
            uncertainty=decision.uncertainty,
            as_of_decision_id=as_of,
            config_hash=self._config_hash,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def record(
        self,
        ranked: RankedCandidates,
        outcome: Outcome,
        trajectory: Trajectory,
        *,
        executed_candidate_id: str | None = None,
        selector_source: SelectorSource | str | None = None,
        eval_metadata: EvalMetadata | None = None,
    ) -> int:
        """Store one executed attempt and return its decision ID.

        `executed_candidate_id` defaults to the selected candidate. If another one was executed,
        `selector_source` must say why.

        Raises:
            ConfigMismatchError: if the ranking was made under another config.
            SelectionError: if the executed candidate or its source is not allowed.
            ValidationError: if the trajectory or a measurement is invalid.
            StaleRankingError: if the run has a newer record than the ranking saw.
            StorageError: if the record cannot be written. Nothing is kept.
        """
        if ranked.config_hash != self._config_hash:
            raise ConfigMismatchError("the ranking was made under another config")
        _check_trajectory(trajectory)
        if executed_candidate_id is None:
            executed_candidate_id = ranked.selected_candidate_id
        by_id = {scored.candidate.candidate_id: scored for scored in ranked.candidates}
        if executed_candidate_id not in by_id:
            raise SelectionError(f"{executed_candidate_id!r} is not in the ranked set")
        executed = by_id[executed_candidate_id]
        record = DecisionRecord(
            ranked=ranked,
            executed=executed,
            selector_source=_resolve_source(ranked, executed_candidate_id, selector_source),
            outcome=outcome,
            vector=self._encoder.encode(ranked.context, executed.candidate),
            eval_metadata=eval_metadata,
        )
        return self._store.commit(record, trajectory)


def _check_candidates(candidates: Sequence[Candidate]) -> None:
    if not candidates:
        raise ValidationError("rerank needs at least one candidate")
    for candidate in candidates:
        if not isinstance(candidate, Candidate):
            raise ValidationError(f"expected a Candidate, got {type(candidate).__name__}")
    if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
        raise ValidationError("candidate IDs must be unique")
    ranked = sorted(candidates, key=lambda candidate: candidate.base_rank)
    ranks = [candidate.base_rank for candidate in ranked]
    if ranks != list(range(1, len(ranked) + 1)):
        raise ValidationError(f"base ranks must be exactly 1 to {len(ranked)}, got {ranks}")
    scores = [candidate.base_score for candidate in ranked]
    if scores != sorted(scores, reverse=True):
        raise ValidationError(f"base scores must not rise with rank, got {scores}")


def _check_trajectory(trajectory: Trajectory) -> None:
    if not isinstance(trajectory, Mapping) or not trajectory:
        raise ValidationError("the trajectory must be a non-empty mapping of arrays")
    for name, array in trajectory.items():
        if not isinstance(name, str) or not name:
            raise ValidationError(f"trajectory names must be non-empty strings, got {name!r}")
        if not isinstance(array, np.ndarray) or array.dtype.hasobject:
            raise ValidationError(f"trajectory {name!r} must be a numpy array without objects")


def _resolve_source(
    ranked: RankedCandidates, executed_candidate_id: str, source: SelectorSource | str | None
) -> SelectorSource:
    is_selected = executed_candidate_id == ranked.selected_candidate_id
    default = SelectorSource.MEMORY if ranked.override else SelectorSource.BASE
    if source is None:
        if not is_selected:
            raise SelectionError(
                f"{executed_candidate_id!r} was not selected, so selector_source is required"
            )
        return default
    try:
        resolved = SelectorSource(source)
    except ValueError as error:
        raise SelectionError(f"unknown selector_source {source!r}") from error
    if resolved in (SelectorSource.BASE, SelectorSource.MEMORY) and not (
        is_selected and resolved is default
    ):
        raise SelectionError(
            f"selector_source {str(resolved)!r} does not fit candidate {executed_candidate_id!r}"
        )
    return resolved
