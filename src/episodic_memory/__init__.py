"""Episodic memory that reranks an agent's candidate actions using stored outcomes."""

from episodic_memory.core.config import (
    FeatureGroup,
    FeatureKind,
    FeatureSchema,
    MemoryConfig,
    NumericFeature,
)
from episodic_memory.core.errors import (
    ConfigMismatchError,
    EpisodicMemoryError,
    HiddenFieldError,
    SchemaMismatchError,
    SelectionError,
    StaleRankingError,
    StorageError,
    ValidationError,
)
from episodic_memory.core.memory import EpisodicMemory
from episodic_memory.core.types import (
    Candidate,
    Context,
    EvalMetadata,
    FallbackReason,
    Outcome,
    RankedCandidates,
    ScoredCandidate,
    SelectorSource,
)

__version__ = "0.1.0"

__all__ = [
    "Candidate",
    "ConfigMismatchError",
    "Context",
    "EpisodicMemory",
    "EpisodicMemoryError",
    "EvalMetadata",
    "FallbackReason",
    "FeatureGroup",
    "FeatureKind",
    "FeatureSchema",
    "HiddenFieldError",
    "MemoryConfig",
    "NumericFeature",
    "Outcome",
    "RankedCandidates",
    "SchemaMismatchError",
    "ScoredCandidate",
    "SelectionError",
    "SelectorSource",
    "StaleRankingError",
    "StorageError",
    "ValidationError",
]
