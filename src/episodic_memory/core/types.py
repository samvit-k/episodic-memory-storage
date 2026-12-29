"""Typed data passed between the agent, the memory core and the stores."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from numbers import Real
from types import MappingProxyType
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from episodic_memory.core.errors import HiddenFieldError, ValidationError

FloatArray = NDArray[np.float64]
Trajectory = Mapping[str, NDArray[Any]]

CONTEXT_SCHEMA_VERSION: Final = "context-1"
CANDIDATE_SCHEMA_VERSION: Final = "candidate-1"
GRAPH_FACTS_VERSION: Final = "graph-1"
AUDIT_SCHEMA_VERSION: Final = "audit-1"

SUCCESS_LABEL: Final = "success"

_HIDDEN_TOKENS: Final = frozenset(
    {
        "hidden",
        "regime",
        "friction",
        "mass",
        "inertia",
        "size",
        "outcome",
        "failure",
        "return",
        "reward",
        "trajectory",
        "future",
    }
)
_INT64_LIMIT: Final = 2**63


def check_not_hidden(names: Iterable[str]) -> None:
    """Reject field names that could carry hidden physics, outcomes or future data.

    Raises:
        HiddenFieldError: if any `_`-separated token of a name is a hidden one.
    """
    for name in names:
        found = _HIDDEN_TOKENS.intersection(name.lower().split("_"))
        if found:
            raise HiddenFieldError(f"{name!r} names a hidden field ({', '.join(sorted(found))})")


def finite_number(name: str, value: object) -> float:
    """The value as a float. Raises `ValidationError` unless it is a finite, non-bool number."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValidationError(f"{name} is too large") from error
    if not math.isfinite(number):
        raise ValidationError(f"{name} must be finite, got {number}")
    return number


def checked_int(name: str, value: object, *, least: int = -_INT64_LIMIT) -> int:
    """The value itself. Raises `ValidationError` unless it is a 64-bit int of at least `least`."""
    if type(value) is not int or not least <= value < _INT64_LIMIT:
        raise ValidationError(f"{name} must be an int of at least {least}, got {value!r}")
    return value


def checked_text(name: str, value: object) -> str:
    """The value itself. Raises `ValidationError` unless it is a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValidationError(f"{name} must be a non-empty string, got {value!r}")
    return value


def sorted_mapping(name: str, values: object) -> dict[str, Any]:
    """A key-sorted copy. Raises `ValidationError` unless it is a mapping with string keys."""
    if not isinstance(values, Mapping):
        raise ValidationError(f"{name} must be a mapping, got {type(values).__name__}")
    for key in values:
        checked_text(f"{name} key", key)
    return dict(sorted(values.items()))


def _set(instance: object, name: str, value: object) -> None:
    object.__setattr__(instance, name, value)


def _set_numbers(instance: object, *names: str) -> None:
    for name in names:
        _set(instance, name, finite_number(name, getattr(instance, name)))


class SelectorSource(StrEnum):
    """What chose the executed candidate."""

    BASE = "base"
    MEMORY = "memory"
    CALIBRATION = "calibration"
    EXPLORATION = "exploration"
    RULE = "rule"


class FallbackReason(StrEnum):
    """Why the critic kept the base choice."""

    MEMORY_DISABLED = "memory_disabled"
    LOW_SUPPORT = "low_support"
    BASE_LOW_SUPPORT = "base_low_support"
    LOW_MARGIN = "low_margin"
    CONFLICT = "conflicting_evidence"


@dataclass(frozen=True, slots=True)
class Context:
    """What the agent observes before acting.

    Raises:
        ValidationError: if a value or the schema version is invalid.
        HiddenFieldError: if a key names a hidden field.
    """

    numeric: Mapping[str, float]
    categorical: Mapping[str, str]
    recent_outcomes: tuple[str, ...]  # labels, oldest first
    schema_version: str = CONTEXT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        numeric = sorted_mapping("numeric", self.numeric)
        categorical = sorted_mapping("categorical", self.categorical)
        check_not_hidden((*numeric, *categorical))
        for key, value in numeric.items():
            numeric[key] = finite_number(key, value)
        for key, value in categorical.items():
            checked_text(key, value)
        if not isinstance(self.recent_outcomes, tuple | list):
            raise ValidationError("recent_outcomes must be a tuple of labels")
        for label in self.recent_outcomes:
            checked_text("recent_outcomes label", label)
        _check_version("context", self.schema_version, CONTEXT_SCHEMA_VERSION)
        _set(self, "numeric", MappingProxyType(numeric))
        _set(self, "categorical", MappingProxyType(categorical))
        _set(self, "recent_outcomes", tuple(self.recent_outcomes))


@dataclass(frozen=True, slots=True)
class Candidate:
    """One proposed action with its base score and rank.

    Raises:
        ValidationError: if a value or the schema version is invalid.
        HiddenFieldError: if a parameter names a hidden field.
    """

    candidate_id: str
    action_family: str
    params: Mapping[str, float]
    base_score: float  # in [0, 1]
    base_rank: int  # 1 is best
    schema_version: str = CANDIDATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        checked_text("candidate_id", self.candidate_id)
        checked_text("action_family", self.action_family)
        params = sorted_mapping("params", self.params)
        check_not_hidden(params)
        for key, value in params.items():
            params[key] = finite_number(key, value)
        _set(self, "params", MappingProxyType(params))
        _set_numbers(self, "base_score")
        if not 0.0 <= self.base_score <= 1.0:
            raise ValidationError(f"base_score must be in [0, 1], got {self.base_score}")
        checked_int("base_rank", self.base_rank, least=1)
        _check_version("candidate", self.schema_version, CANDIDATE_SCHEMA_VERSION)


@dataclass(frozen=True, slots=True)
class Outcome:
    """The measured result of one executed attempt."""

    label: str
    failure_type: str | None  # None if and only if the label is "success"
    return_value: float  # raw, not clipped
    measurements: Mapping[str, float]  # bools are stored as 0.0 or 1.0

    def __post_init__(self) -> None:
        checked_text("label", self.label)
        if (self.failure_type is None) != (self.label == SUCCESS_LABEL):
            raise ValidationError(
                f"failure_type {self.failure_type!r} contradicts label {self.label!r}"
            )
        if self.failure_type is not None:
            checked_text("failure_type", self.failure_type)
        _set_numbers(self, "return_value")
        measurements = sorted_mapping("measurements", self.measurements)
        for key, value in measurements.items():
            is_bool = isinstance(value, bool | np.bool_)
            measurements[key] = float(value) if is_bool else finite_number(key, value)
        _set(self, "measurements", MappingProxyType(measurements))


@dataclass(frozen=True, slots=True)
class EvalMetadata:
    """Hidden evaluation labels. Stored, but never read by retrieval, evidence or the critic."""

    episode_id: str
    block_index: int
    phase: str
    hidden_regime: str
    hidden_friction: float
    hidden_mass_kg: float
    hidden_cube_size_m: float

    def __post_init__(self) -> None:
        for name in ("episode_id", "phase", "hidden_regime"):
            checked_text(name, getattr(self, name))
        checked_int("block_index", self.block_index)
        _set_numbers(self, "hidden_friction", "hidden_mass_kg", "hidden_cube_size_m")


@dataclass(frozen=True, slots=True)
class Neighbor:
    """Everything a store may reveal about a past record."""

    decision_id: int
    distance: float
    action_family: str
    succeeded: bool
    return_value: float

    def __post_init__(self) -> None:
        checked_int("decision_id", self.decision_id)
        _set_numbers(self, "distance", "return_value")


@dataclass(frozen=True, slots=True)
class GraphPath:
    """Two hops: from the seed decisions to a shared node, and from it to `decision_id`."""

    decision_id: int
    relation: str
    node_id: str
    seed_ids: tuple[int, ...]  # ascending


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """One past attempt used as evidence for a candidate."""

    decision_id: int
    distance: float
    hops: int  # 0 retrieved, 2 filled
    weight: float  # final, after decay and cap
    succeeded: bool
    return_value: float
    paths: tuple[GraphPath, ...]  # empty except for graph fills

    def __post_init__(self) -> None:
        checked_int("decision_id", self.decision_id)
        checked_int("hops", self.hops, least=0)
        _set_numbers(self, "distance", "weight", "return_value")


@dataclass(frozen=True, slots=True)
class Evidence:
    """A candidate's evidence: retrieved records first, then filled ones."""

    records: tuple[EvidenceRecord, ...]

    @property
    def retrieved_ids(self) -> tuple[int, ...]:
        return tuple(record.decision_id for record in self.records if record.hops == 0)

    @property
    def expanded_ids(self) -> tuple[int, ...]:
        return tuple(record.decision_id for record in self.records if record.hops > 0)

    @property
    def total_weight(self) -> float:
        return math.fsum(record.weight for record in self.records)

    @property
    def graph_paths(self) -> tuple[GraphPath, ...]:
        return tuple(path for record in self.records for path in record.paths)


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    """A candidate with the critic's components and final score."""

    candidate: Candidate
    evidence: Evidence
    remembered_return: float
    failure_risk: float
    support: float
    uncertainty: float | None  # None when support is 0
    final_score: float

    def __post_init__(self) -> None:
        _set_numbers(self, "remembered_return", "failure_risk", "support", "final_score")
        if self.uncertainty is not None:
            _set_numbers(self, "uncertainty")


@dataclass(frozen=True, slots=True)
class RankedCandidates:
    """The result of one rerank."""

    context: Context
    candidates: tuple[ScoredCandidate, ...]  # by descending final score, then base rank
    base_candidate_id: str
    selected_candidate_id: str
    override: bool
    fallback_reason: FallbackReason | None
    support: float
    margin: float
    uncertainty: float | None
    as_of_decision_id: int  # last committed ID in the run, 0 if none
    config_hash: str
    latency_ms: float = field(compare=False)

    def __post_init__(self) -> None:
        checked_int("as_of_decision_id", self.as_of_decision_id, least=0)
        _set_numbers(self, "support", "margin", "latency_ms")
        if self.uncertainty is not None:
            _set_numbers(self, "uncertainty")

    @property
    def selected(self) -> ScoredCandidate:
        for scored in self.candidates:
            if scored.candidate.candidate_id == self.selected_candidate_id:
                return scored
        raise ValidationError(f"{self.selected_candidate_id!r} is not in the ranked set")

    @property
    def evidence_ids(self) -> tuple[int, ...]:
        """The selected candidate's retrieved IDs, then its expanded ones."""
        evidence = self.selected.evidence
        return evidence.retrieved_ids + evidence.expanded_ids

    @property
    def graph_paths(self) -> tuple[GraphPath, ...]:
        """The selected candidate's graph paths."""
        return self.selected.evidence.graph_paths


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """One executed attempt, as handed to the store."""

    ranked: RankedCandidates
    executed: ScoredCandidate
    selector_source: SelectorSource
    outcome: Outcome
    vector: FloatArray
    eval_metadata: EvalMetadata | None


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """One audit row. The fields are the columns of `audit_entries`, without its own ID."""

    decision_id: int
    run_id: str
    base_candidate_id: str
    selected_candidate_id: str  # the executed candidate
    selector_source: str
    override: int
    fallback_reason: str | None
    support: float
    margin: float
    evidence_count: int
    evidence_weight_total: float
    retrieved_decision_ids_json: str
    expanded_decision_ids_json: str
    graph_paths_json: str
    candidate_scores_json: str
    latency_ms: float
    created_at: str


def _check_version(name: str, actual: str, expected: str) -> None:
    if actual != expected:
        raise ValidationError(f"{name} schema version must be {expected!r}, got {actual!r}")
