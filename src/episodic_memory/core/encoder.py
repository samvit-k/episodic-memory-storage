"""Retrieval keys: pre-action context plus candidate parameters, with fixed normalization."""

from collections.abc import Collection
from typing import Final

import numpy as np

from episodic_memory.core.config import FeatureGroup, FeatureKind, FeatureSchema, NumericFeature
from episodic_memory.core.errors import SchemaMismatchError, ValidationError
from episodic_memory.core.types import Candidate, Context, FloatArray

_UNIT_TOLERANCE: Final = 1e-6
_BLOB_DTYPE: Final = np.dtype("<f8")
# Rounding error must not order equal distances, because ties break by decision ID.
_DISTANCE_DECIMALS: Final = 12


class FeatureEncoder:
    """Encodes one key per candidate.

    Components are unweighted and in [0, 1]. The weights apply only in the distance, where they
    make each group's largest squared distance equal its weight.
    """

    def __init__(self, schema: FeatureSchema) -> None:
        names: list[str] = []
        weights: list[float] = []
        for group in schema.groups:
            group_names = _component_names(group)
            names += group_names
            weights += [_component_weight(group)] * len(group_names)
        self._schema = schema
        self.dim: int = len(names)
        self.component_names: tuple[str, ...] = tuple(names)
        self.weights: FloatArray = np.array(weights, dtype=np.float64)
        self.weights.setflags(write=False)

    def encode(self, context: Context, candidate: Candidate) -> FloatArray:
        """The candidate's key in this context, as a read-only array.

        Raises:
            ValidationError: if the fields are not exactly the declared ones, or a value is
                unknown or out of range.
        """
        schema = self._schema
        _check_fields("context numeric", context.numeric, schema.numeric_fields)
        _check_fields("context categorical", context.categorical, schema.categorical_fields)
        _check_fields("candidate params", candidate.params, schema.param_fields)
        if len(context.recent_outcomes) > schema.history_length:
            raise ValidationError(
                f"at most {schema.history_length} recent outcomes, "
                f"got {len(context.recent_outcomes)}"
            )
        components: list[float] = []
        for group in schema.groups:
            components += self._encode_group(group, context, candidate)
        vector = np.array(components, dtype=np.float64)
        vector.setflags(write=False)
        return vector

    def to_blob(self, vector: FloatArray) -> bytes:
        """The key as little-endian float64 bytes."""
        if vector.shape != (self.dim,):
            raise SchemaMismatchError(f"a key has shape ({self.dim},), got {vector.shape}")
        return vector.astype(_BLOB_DTYPE).tobytes()

    def from_blob(self, blob: bytes, *, dim: int, version: str) -> FloatArray:
        """Read a stored key as a read-only array.

        Raises:
            SchemaMismatchError: if it was written under another schema version or size.
        """
        if version != self._schema.version:
            raise SchemaMismatchError(
                f"stored key uses feature schema {version!r}, expected {self._schema.version!r}"
            )
        if dim != self.dim or len(blob) != self.dim * _BLOB_DTYPE.itemsize:
            raise SchemaMismatchError(
                f"stored key has dimension {dim} and {len(blob)} bytes, "
                f"expected dimension {self.dim}"
            )
        vector = np.frombuffer(blob, dtype=_BLOB_DTYPE).astype(np.float64)
        vector.setflags(write=False)
        return vector

    def _encode_group(
        self, group: FeatureGroup, context: Context, candidate: Candidate
    ) -> list[float]:
        match group.kind:
            case FeatureKind.PARAMETER:
                return [_normalize(f, candidate.params[f.name]) for f in group.features]
            case FeatureKind.NUMERIC:
                return [_normalize(f, context.numeric[f.name]) for f in group.features]
            case FeatureKind.UNIT_VECTOR:
                values = [context.numeric[f.name] for f in group.features]
                if abs(sum(value * value for value in values) - 1.0) > _UNIT_TOLERANCE:
                    raise ValidationError(f"{group.name} must be a unit vector, got {values}")
                return [_normalize(f, v) for f, v in zip(group.features, values, strict=True)]
            case FeatureKind.HISTORY:
                recent = context.recent_outcomes
                return [recent.count(label) / self._schema.history_length for label in group.values]
            case FeatureKind.CATEGORICAL:
                assert group.field is not None  # guaranteed by FeatureGroup
                return _one_hot(group, context.categorical[group.field])
            case FeatureKind.FAMILY:
                return _one_hot(group, candidate.action_family)


def weighted_distances(matrix: FloatArray, query: FloatArray, weights: FloatArray) -> FloatArray:
    """Weighted Euclidean distance from the query to every row, rounded to 12 decimals."""
    distances: FloatArray = np.sqrt(np.sum(weights * (matrix - query) ** 2, axis=1))
    return distances.round(_DISTANCE_DECIMALS)


def _component_names(group: FeatureGroup) -> list[str]:
    match group.kind:
        case FeatureKind.CATEGORICAL:
            return [f"{group.field}={value}" for value in group.values]
        case FeatureKind.FAMILY:
            return [f"family={value}" for value in group.values]
        case FeatureKind.HISTORY:
            return [f"recent:{value}" for value in group.values]
        case _:
            return [feature.name for feature in group.features]


def _component_weight(group: FeatureGroup) -> float:
    match group.kind:
        case FeatureKind.UNIT_VECTOR:
            return group.weight  # opposite unit vectors are 1 apart after halving
        case FeatureKind.CATEGORICAL | FeatureKind.FAMILY:
            return group.weight / 2  # two different one-hot vectors differ in two places
        case FeatureKind.HISTORY:
            return group.weight / len(group.values)
        case _:
            return group.weight / len(group.features)


def _normalize(feature: NumericFeature, value: float) -> float:
    if not feature.low <= value <= feature.high:
        raise ValidationError(
            f"{feature.name} must be in [{feature.low}, {feature.high}], got {value}"
        )
    return (value - feature.low) / (feature.high - feature.low)


def _one_hot(group: FeatureGroup, value: str) -> list[float]:
    if value not in group.values:
        raise ValidationError(f"{group.name} must be one of {group.values}, got {value!r}")
    return [float(value == known) for known in group.values]


def _check_fields(name: str, actual: Collection[str], declared: Collection[str]) -> None:
    missing, extra = set(declared) - set(actual), set(actual) - set(declared)
    if missing or extra:
        raise ValidationError(f"{name}: missing {sorted(missing)}, unexpected {sorted(extra)}")
