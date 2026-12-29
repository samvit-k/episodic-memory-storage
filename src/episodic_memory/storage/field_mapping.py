"""Maps core types to the Lift schema's columns and graph names, and back.

This is the only module that knows them. The core types stay generic.
"""

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any, Final

from episodic_memory.core.config import FeatureSchema, MemoryConfig, used_categories
from episodic_memory.core.critic import decide
from episodic_memory.core.errors import ValidationError
from episodic_memory.core.types import (
    AUDIT_SCHEMA_VERSION,
    SUCCESS_LABEL,
    AuditEntry,
    Candidate,
    Context,
    DecisionRecord,
    Outcome,
    ScoredCandidate,
    SelectorSource,
)

DECISION_NODE_TYPE: Final = "Decision"
INDEX_COLUMNS: Final = (
    "decision_id",
    "context_json",
    "candidate_family",
    "outcome",
    "return_value",
    "vector_blob",
    "vector_dim",
    "feature_schema_version",
)

_OBJECT_NAME: Final = "Cube"
_FINISH_CUES: Final = {"matte": "MatteCube", "glossy": "GlossyCube"}
_UNSPECIFIED: Final = "unspecified"
_MAX_SQLITE_INTEGER: Final = 2**63 - 1


@dataclass(frozen=True, slots=True)
class GraphFact:
    """A shared node and the relation that links a decision to it."""

    relation: str
    node_type: str
    name: str

    @property
    def node_id(self) -> str:
        return node_id(self.node_type, self.name)


def node_id(node_type: str, name: str) -> str:
    return f"{node_type}:{name}"


def graph_facts(
    finish: str, family: str, outcome: str, failure_type: str | None
) -> tuple[GraphFact, ...]:
    """The shared nodes of one decision, in the order their edges are written.

    Raises:
        ValidationError: if the finish has no context cue.
    """
    if finish not in _FINISH_CUES:
        raise ValidationError(f"finish must be one of {tuple(_FINISH_CUES)}, got {finish!r}")
    facts = [
        GraphFact("HAS_CONTEXT", "ContextCue", _FINISH_CUES[finish]),
        GraphFact("ON_OBJECT", "ObjectType", _OBJECT_NAME),
        GraphFact("USED_ACTION", "ActionFamily", f"{_camel_case(family)}Grasp"),
        GraphFact("HAD_OUTCOME", "Outcome", _camel_case(outcome)),
    ]
    if failure_type is not None:
        facts.append(GraphFact("FAILED_WITH", "FailureType", _camel_case(failure_type)))
    return tuple(facts)


def record_facts(record: DecisionRecord) -> tuple[GraphFact, ...]:
    """The graph facts of a record that is about to be written."""
    return graph_facts(
        _finish(record.ranked.context),
        record.executed.candidate.action_family,
        record.outcome.label,
        record.outcome.failure_type,
    )


def ignored_relations(schema: FeatureSchema) -> frozenset[str]:
    """Relations that expansion must not follow, because their category has weight 0."""
    return frozenset() if "finish" in used_categories(schema) else frozenset({"HAS_CONTEXT"})


def decision_columns(
    record: DecisionRecord, config: MemoryConfig, vector_blob: bytes
) -> dict[str, Any]:
    """The `decisions` columns that do not depend on the new row's IDs, time or file.

    `episode_id` is absent when the record has no evaluation metadata.

    Raises:
        ValidationError: if a required measurement or the finish is missing or invalid.
    """
    context, executed = record.ranked.context, record.executed
    candidate, evidence = executed.candidate, executed.evidence
    outcome, metadata = record.outcome, record.eval_metadata
    columns: dict[str, Any] = {
        "run_id": config.run_id,
        "block_index": -1,
        "phase": _UNSPECIFIED,
        "selector_source": str(record.selector_source),
        "finish": _finish(context),
        "context_json": to_json(
            {
                "schema_version": context.schema_version,
                "numeric": dict(context.numeric),
                "categorical": dict(context.categorical),
                "recent_outcomes": context.recent_outcomes,
            }
        ),
        "candidate_id": candidate.candidate_id,
        "candidate_family": candidate.action_family,
        "candidate_params_json": to_json(dict(candidate.params)),
        "base_score": candidate.base_score,
        "base_rank": candidate.base_rank,
        "final_score": executed.final_score,
        "override": _is_override(record),
        "retrieved_decision_ids_json": to_json(evidence.retrieved_ids),
        "expanded_decision_ids_json": to_json(evidence.expanded_ids),
        "evidence_weight_total": evidence.total_weight,
        "outcome": outcome.label,
        "failure_type": outcome.failure_type,
        "return_value": outcome.return_value,
        "max_cube_height_m": _measurement(outcome, "max_cube_height_m"),
        "grasp_established": _whole_measurement(outcome, "grasp_established", most=1),
        "hold_steps": _whole_measurement(outcome, "hold_steps"),
        "vector_blob": vector_blob,
        "vector_dim": record.vector.size,
        "feature_schema_version": config.feature_schema.version,
        "candidate_set_version": config.candidate_set_version,
        "critic_version": config.critic_version,
        "seed": config.seed,
        "pose_sequence_id": config.pose_sequence_id,
        "regime_schedule_id": config.regime_schedule_id,
        "hidden_regime": _UNSPECIFIED,
        "hidden_friction": -1.0,
        "hidden_mass_kg": -1.0,
        "hidden_cube_size_m": -1.0,
    }
    if metadata is not None:
        columns |= asdict(metadata)
    return columns


def audit_entry(
    record: DecisionRecord, config: MemoryConfig, *, decision_id: int, created_at: str
) -> AuditEntry:
    """The audit row that explains a record's selection."""
    ranked, evidence = record.ranked, record.executed.evidence
    decision = decide(ranked.candidates, config)
    critic = {
        "mode": config.critic_mode,
        "winner_candidate_id": decision.winner_candidate_id,
        "selected_candidate_id": ranked.selected_candidate_id,
        "override": ranked.override,
        "fallback_reason": ranked.fallback_reason,
        "support": ranked.support,
        "margin": ranked.margin,
        "uncertainty": ranked.uncertainty,
    }
    by_id = {scored.candidate.candidate_id: scored.evidence for scored in ranked.candidates}
    return AuditEntry(
        decision_id=decision_id,
        run_id=config.run_id,
        base_candidate_id=ranked.base_candidate_id,
        selected_candidate_id=record.executed.candidate.candidate_id,
        selector_source=str(record.selector_source),
        override=_is_override(record),
        fallback_reason=None if ranked.fallback_reason is None else str(ranked.fallback_reason),
        support=ranked.support,
        margin=ranked.margin,
        evidence_count=len(evidence.records),
        evidence_weight_total=evidence.total_weight,
        retrieved_decision_ids_json=to_json({k: e.retrieved_ids for k, e in by_id.items()}),
        expanded_decision_ids_json=to_json({k: e.expanded_ids for k, e in by_id.items()}),
        graph_paths_json=to_json(
            {k: [asdict(path) for path in e.graph_paths] for k, e in by_id.items()}
        ),
        candidate_scores_json=to_json(
            {
                "schema_version": AUDIT_SCHEMA_VERSION,
                "critic": critic,
                "candidates": [_score_entry(scored) for scored in ranked.candidates],
            }
        ),
        latency_ms=ranked.latency_ms,
        created_at=created_at,
    )


def stored_context(row: sqlite3.Row) -> Context:
    """The context of a stored decision."""
    return Context(**json.loads(row["context_json"]))


def stored_candidate(row: sqlite3.Row) -> Candidate:
    """The executed candidate of a stored decision."""
    return Candidate(
        candidate_id=row["candidate_id"],
        action_family=row["candidate_family"],
        params=json.loads(row["candidate_params_json"]),
        base_score=row["base_score"],
        base_rank=row["base_rank"],
    )


def stored_facts(row: sqlite3.Row) -> tuple[GraphFact, ...]:
    """The graph facts a stored decision should have."""
    return graph_facts(row["finish"], row["candidate_family"], row["outcome"], row["failure_type"])


def succeeded(row: sqlite3.Row) -> bool:
    return bool(row["outcome"] == SUCCESS_LABEL)


def to_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _score_entry(scored: ScoredCandidate) -> dict[str, Any]:
    candidate, evidence = scored.candidate, scored.evidence
    return {
        "candidate_id": candidate.candidate_id,
        "action_family": candidate.action_family,
        "base_score": candidate.base_score,
        "base_rank": candidate.base_rank,
        "remembered_return": scored.remembered_return,
        "failure_risk": scored.failure_risk,
        "support": scored.support,
        "uncertainty": scored.uncertainty,
        "final_score": scored.final_score,
        "retrieved_count": len(evidence.retrieved_ids),
        "expanded_count": len(evidence.expanded_ids),
        "evidence_count": len(evidence.records),
        "evidence_weight": evidence.total_weight,
        "evidence": [
            {
                "decision_id": record.decision_id,
                "distance": record.distance,
                "weight": record.weight,
                "hops": record.hops,
            }
            for record in evidence.records
        ],
    }


def _is_override(record: DecisionRecord) -> int:
    return int(record.selector_source is SelectorSource.MEMORY)


def _finish(context: Context) -> str:
    if "finish" not in context.categorical:
        raise ValidationError("the context lacks the category 'finish'")
    return context.categorical["finish"]


def _measurement(outcome: Outcome, name: str) -> float:
    if name not in outcome.measurements:
        raise ValidationError(f"the outcome lacks the measurement {name!r}")
    return outcome.measurements[name]


def _whole_measurement(outcome: Outcome, name: str, most: int = _MAX_SQLITE_INTEGER) -> int:
    value = _measurement(outcome, name)
    if not value.is_integer() or not 0 <= value <= most:
        raise ValidationError(f"{name} must be a whole number in [0, {most}], got {value}")
    return int(value)


def _camel_case(label: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in label.split("_"))
