"""Feature schema and experiment config. Both are versioned and hashed with every run."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Literal, get_args

from episodic_memory.core.errors import ValidationError
from episodic_memory.core.types import (
    AUDIT_SCHEMA_VERSION,
    CANDIDATE_SCHEMA_VERSION,
    CONTEXT_SCHEMA_VERSION,
    GRAPH_FACTS_VERSION,
    check_not_hidden,
    checked_int,
    checked_text,
    finite_number,
    sorted_mapping,
)

Variant = Literal["base", "finish_rule", "vector", "flat", "graph"]
CriticMode = Literal["combined", "return_only", "risk_only"]

CONFIG_SCHEMA_VERSION: Final = 1
_MEMORY_VARIANTS: Final = frozenset({"vector", "flat", "graph"})


class FeatureKind(StrEnum):
    NUMERIC = "numeric"
    UNIT_VECTOR = "unit_vector"
    CATEGORICAL = "categorical"
    HISTORY = "history"
    FAMILY = "family"
    PARAMETER = "parameter"


_RANGED_KINDS: Final = frozenset(
    {FeatureKind.NUMERIC, FeatureKind.UNIT_VECTOR, FeatureKind.PARAMETER}
)


@dataclass(frozen=True, slots=True)
class NumericFeature:
    """A number with a fixed, inclusive normalization range."""

    name: str
    low: float
    high: float

    def __post_init__(self) -> None:
        checked_text("feature name", self.name)
        for bound in ("low", "high"):
            value = finite_number(f"{self.name} {bound}", getattr(self, bound))
            object.__setattr__(self, bound, value)
        if self.low >= self.high:
            raise ValidationError(f"{self.name} needs low < high, got {self.low}, {self.high}")


@dataclass(frozen=True, slots=True)
class FeatureGroup:
    """Features that share one weight, the group's largest squared distance."""

    name: str
    kind: FeatureKind
    weight: float
    features: tuple[NumericFeature, ...] = ()  # NUMERIC, UNIT_VECTOR, PARAMETER
    field: str | None = None  # CATEGORICAL: the context key
    values: tuple[str, ...] = ()  # CATEGORICAL, FAMILY, HISTORY labels

    def __post_init__(self) -> None:
        checked_text("group name", self.name)
        if not isinstance(self.kind, FeatureKind):
            raise ValidationError(f"{self.name} has unknown kind {self.kind!r}")
        object.__setattr__(self, "weight", finite_number(f"{self.name} weight", self.weight))
        if self.weight < 0:
            raise ValidationError(f"{self.name} weight must not be negative, got {self.weight}")
        ranged = self.kind in _RANGED_KINDS
        if bool(self.features) != ranged or bool(self.values) == ranged:
            wanted = "features only" if ranged else "values only"
            raise ValidationError(f"{self.name} is {self.kind} and takes {wanted}")
        if (self.field is not None) != (self.kind is FeatureKind.CATEGORICAL):
            raise ValidationError(f"{self.name}: a field belongs to categorical groups only")
        for value in self.values:
            checked_text(f"{self.name} value", value)
        _check_unique(f"{self.name} values", self.values)
        if self.kind is FeatureKind.UNIT_VECTOR and (
            len(self.features) != 2 or any((f.low, f.high) != (-1.0, 1.0) for f in self.features)
        ):
            raise ValidationError(f"{self.name} needs two features with range (-1, 1)")


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    """The exact fields of a context and candidate, and how they form the key.

    Raises:
        ValidationError: if the declaration is inconsistent.
        HiddenFieldError: if it declares a hidden field.
    """

    version: str
    groups: tuple[FeatureGroup, ...]
    history_length: int
    context_only: tuple[str, ...] = ()  # required in Context.numeric, stored, never encoded

    def __post_init__(self) -> None:
        checked_text("feature schema version", self.version)
        if not self.groups:
            raise ValidationError("a feature schema needs at least one group")
        has_history = any(group.kind is FeatureKind.HISTORY for group in self.groups)
        checked_int("history_length", self.history_length, least=1 if has_history else 0)
        for name in self.context_only:
            checked_text("context_only name", name)
        for declared in (self.numeric_fields, self.categorical_fields, self.param_fields):
            check_not_hidden(declared)
            _check_unique("declared fields", declared)
        _check_unique("group names", tuple(group.name for group in self.groups))

    @property
    def numeric_fields(self) -> tuple[str, ...]:
        """Every key `Context.numeric` must have."""
        encoded = self._feature_names(FeatureKind.NUMERIC, FeatureKind.UNIT_VECTOR)
        return encoded + self.context_only

    @property
    def categorical_fields(self) -> tuple[str, ...]:
        """Every key `Context.categorical` must have."""
        return tuple(group.field for group in self.groups if group.field is not None)

    @property
    def param_fields(self) -> tuple[str, ...]:
        """Every key `Candidate.params` must have."""
        return self._feature_names(FeatureKind.PARAMETER)

    def _feature_names(self, *kinds: FeatureKind) -> tuple[str, ...]:
        return tuple(f.name for group in self.groups if group.kind in kinds for f in group.features)


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryConfig:
    """Everything that fixes one run. Variants differ by config only.

    Raises:
        ValidationError: if a value is invalid, or the bandwidth does not fit the variant.
    """

    experiment_id: str
    run_id: str
    variant: Variant
    seed: int
    pose_sequence_id: str
    regime_schedule_id: str
    candidate_set_version: str
    feature_schema: FeatureSchema
    bandwidth: float | None  # None only for variants without memory
    software_versions: Mapping[str, str]  # the pinned versions
    critic_version: str = "critic-1"
    critic_mode: CriticMode = "combined"
    max_evidence_records: int = 16
    seed_records: int = 8  # flat and graph
    evidence_weight_cap: float = 8.0
    path_decay: float = 0.5
    return_weight: float = 0.7
    risk_weight: float = 0.9
    min_support: float = 3.0
    min_margin: float = 0.08
    max_conflict: float = 0.25
    schema_version: int = CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in (
            "experiment_id",
            "run_id",
            "pose_sequence_id",
            "regime_schedule_id",
            "candidate_set_version",
            "critic_version",
        ):
            checked_text(name, getattr(self, name))
        _check_literal("variant", self.variant, get_args(Variant))
        _check_literal("critic_mode", self.critic_mode, get_args(CriticMode))
        if not isinstance(self.feature_schema, FeatureSchema):
            raise ValidationError("feature_schema must be a FeatureSchema")
        if type(self.schema_version) is not int or self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ValidationError(f"unsupported config schema version {self.schema_version!r}")

        checked_int("seed", self.seed)
        checked_int("max_evidence_records", self.max_evidence_records, least=1)
        checked_int("seed_records", self.seed_records, least=1)
        if self.seed_records > self.max_evidence_records:
            raise ValidationError("seed_records must not exceed max_evidence_records")

        # Stored as floats, so 8 and 8.0 give the same hash.
        for name in ("evidence_weight_cap", "min_support", "path_decay"):
            if self._set_float(name) <= 0:
                raise ValidationError(f"{name} must be positive")
        if self.path_decay > 1:
            raise ValidationError(f"path_decay must be in (0, 1], got {self.path_decay}")
        for name in ("return_weight", "risk_weight", "min_margin", "max_conflict"):
            if self._set_float(name) < 0:
                raise ValidationError(f"{name} must not be negative")

        if not self.uses_memory:
            if self.bandwidth is not None:
                raise ValidationError(f"variant {self.variant!r} takes no bandwidth")
        elif self.bandwidth is None:
            raise ValidationError(f"variant {self.variant!r} needs a bandwidth")
        elif self._set_float("bandwidth") <= 0:
            raise ValidationError(f"bandwidth must be positive, got {self.bandwidth}")

        versions = sorted_mapping("software_versions", self.software_versions)
        for name, version in versions.items():
            checked_text(name, version)
        object.__setattr__(self, "software_versions", MappingProxyType(versions))

    @property
    def uses_memory(self) -> bool:
        return self.variant in _MEMORY_VARIANTS

    @property
    def config_hash(self) -> str:
        """SHA-256 of `to_json()`, in hex."""
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    def to_json(self) -> str:
        """Canonical JSON of every field and every data schema version."""
        content = {field.name: getattr(self, field.name) for field in fields(self)}
        content["feature_schema"] = asdict(self.feature_schema)
        content["software_versions"] = dict(self.software_versions)
        content["context_schema_version"] = CONTEXT_SCHEMA_VERSION
        content["candidate_schema_version"] = CANDIDATE_SCHEMA_VERSION
        content["graph_facts_version"] = GRAPH_FACTS_VERSION
        content["audit_schema_version"] = AUDIT_SCHEMA_VERSION
        return json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def _set_float(self, name: str) -> float:
        value = finite_number(name, getattr(self, name))
        object.__setattr__(self, name, value)
        return value


def used_categories(schema: FeatureSchema) -> frozenset[str]:
    """The categorical context fields that retrieval may use: those with a weight above 0."""
    return frozenset(g.field for g in schema.groups if g.field is not None and g.weight > 0)


def _check_literal(name: str, value: object, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValidationError(f"{name} must be one of {allowed}, got {value!r}")


def _check_unique(name: str, values: tuple[str, ...]) -> None:
    if len(set(values)) != len(values):
        raise ValidationError(f"{name} must be unique, got {values}")
