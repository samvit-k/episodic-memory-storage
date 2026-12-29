"""Errors raised by the memory library."""


class EpisodicMemoryError(Exception):
    """Base class of every error the library raises on purpose."""


class ValidationError(EpisodicMemoryError, ValueError):
    """A value is missing, unknown, not finite, out of range or of the wrong type."""


class HiddenFieldError(ValidationError):
    """An agent-side structure names a hidden or outcome field."""


class SelectionError(ValidationError):
    """The executed candidate or its selector source is not allowed for this ranking."""


class SchemaMismatchError(EpisodicMemoryError):
    """The feature schema version, vector size or database schema differs."""


class ConfigMismatchError(EpisodicMemoryError):
    """The run or the ranking was made under another config."""


class StaleRankingError(EpisodicMemoryError):
    """A record was committed to the run after this ranking was made."""


class StorageError(EpisodicMemoryError):
    """SQLite or the file system failed. The original error is `__cause__`."""
