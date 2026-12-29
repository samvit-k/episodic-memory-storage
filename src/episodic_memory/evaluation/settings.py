"""The evaluation config: seeds, budgets, conditions, and the memory config of every run."""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Final, Literal, get_args

from episodic_memory.adapters.lift.regimes import LiftSetup, read_toml
from episodic_memory.adapters.lift.runner import make_run_config
from episodic_memory.core.config import CriticMode, FeatureSchema, MemoryConfig, Variant
from episodic_memory.core.errors import ValidationError
from episodic_memory.core.types import checked_int, checked_text, finite_number
from episodic_memory.evaluation.metrics import VARIANTS_WITHOUT_MEMORY

Track = Literal["online", "frozen"]
Mode = Literal["rehearsal", "final"]

ARTIFACTS: Final = Path("artifacts/m6")
FROZEN_STORE_EXPERIMENT: Final = "m6-frozen-store"

_SCHEMA_VERSION: Final = 1
_DROPPABLE: Final = ("finish", "recent_history")
_SHA256: Final = re.compile(r"[0-9a-f]{64}")

_TOP_KEYS: Final = frozenset(
    {
        "schema_version",
        "experiment_id",
        "regimes",
        "preregistration",
        "attempts_per_block",
        "seeds",
        "bandwidth",
        "frozen_store",
        "budget",
        "bootstrap",
        "matte_check",
        "condition",
    }
)
_BUDGET_KEYS: Final = frozenset(
    {
        "max_evidence_records",
        "seed_records",
        "evidence_weight_cap",
        "path_decay",
        "return_weight",
        "risk_weight",
        "min_support",
        "min_margin",
        "max_conflict",
    }
)
_CONDITION_KEYS: Final = frozenset({"name", "tracks", "variant"})
_ABLATION_KEYS: Final = frozenset({"calibrated", "critic_mode", "drop_feature", "shuffle_outcomes"})


@dataclass(frozen=True, slots=True)
class Condition:
    """One row of the comparison. An ablation is the graph variant with one change."""

    name: str
    tracks: tuple[Track, ...]
    variant: Variant
    calibrated: bool = True
    critic_mode: CriticMode = "combined"
    drop_feature: Literal["finish", "recent_history"] | None = None
    shuffle_outcomes: bool = False

    @property
    def is_ablation(self) -> bool:
        return self != Condition(self.name, self.tracks, self.variant)


@dataclass(frozen=True, slots=True)
class EvalSettings:
    """The checked content of the config. Paths are relative to the repository root."""

    path: Path
    sha256: str  # of the config's bytes
    experiment_id: str
    regimes: Path
    preregistration: Path
    attempts_per_block: int
    bandwidth_seeds: tuple[int, ...]
    frozen_store_seeds: tuple[int, ...]
    rehearsal_seed: int
    final_seeds: tuple[int, ...]
    bandwidth_grid: tuple[float, ...]
    min_median_support: float
    bandwidth: float | None  # None until it is selected
    selection_sha256: str | None
    frozen_store_path: Path
    frozen_store_records: int
    frozen_store_sha256: str | None  # None until the store is built
    bootstrap_resamples: int
    bootstrap_seed: int
    max_success_loss: float
    max_extra_steps: float
    conditions: tuple[Condition, ...]

    @property
    def runs(self) -> tuple[tuple[Track, Condition], ...]:
        """Every run of one seed: conditions in config order, online before frozen."""
        return tuple(
            (track, condition)
            for track in get_args(Track)
            for condition in self.conditions
            if track in condition.tracks
        )


def load_settings(path: Path) -> EvalSettings:
    """Read and check the evaluation config.

    Raises:
        OSError: if the file cannot be read.
        ValidationError: if it is not TOML, or a key or value breaks a rule of the evaluation.
    """
    declared, sha256 = read_toml(path)
    try:
        return _parse(path, sha256, declared)
    except ValidationError as error:
        raise ValidationError(f"{path}: {error}") from error


def drop_feature(schema: FeatureSchema, group: str) -> FeatureSchema:
    """The schema with one group's weight at 0, under a version of its own.

    Raises:
        ValidationError: if the schema has no such group.
    """
    if group not in {g.name for g in schema.groups}:
        raise ValidationError(f"the feature schema has no group {group!r}")
    return replace(
        schema,
        version=f"{schema.version}/no-{group.replace('_', '-')}",
        groups=tuple(replace(g, weight=0.0) if g.name == group else g for g in schema.groups),
    )


def frozen_store_config(seed: int, setup: LiftSetup) -> MemoryConfig:
    """The config of the run that puts one seed into the frozen store."""
    return make_run_config(
        "base", seed, setup, experiment_id=FROZEN_STORE_EXPERIMENT, bandwidth=None
    )


def frozen_source_runs(settings: EvalSettings) -> tuple[str, ...]:
    """The runs inside the frozen store, one per seed."""
    return tuple(f"{FROZEN_STORE_EXPERIMENT}/base/seed-{s}" for s in settings.frozen_store_seeds)


def condition_config(
    condition: Condition,
    track: Track,
    seed: int,
    setup: LiftSetup,
    settings: EvalSettings,
    *,
    mode: Mode,
) -> MemoryConfig:
    """The memory config of one run.

    Raises:
        ValidationError: if the condition is not in this track, or the config still lacks the
            bandwidth or the frozen store's hash that the run needs.
    """
    if track not in condition.tracks:
        raise ValidationError(f"condition {condition.name!r} has no {track} track")
    uses_memory = condition.variant not in VARIANTS_WITHOUT_MEMORY
    if uses_memory and settings.bandwidth is None:
        raise ValidationError("the config has no bandwidth value yet")
    experiment_id = f"{settings.experiment_id}-{mode}"
    if track == "frozen":
        if settings.frozen_store_sha256 is None:
            raise ValidationError("the config has no frozen store hash yet")
        experiment_id += f"/store-{settings.frozen_store_sha256[:12]}"
    config = make_run_config(
        condition.variant,
        seed,
        setup,
        experiment_id=experiment_id,
        bandwidth=settings.bandwidth if uses_memory else None,
        calibrated=is_calibrated(condition, track),
        attempts_per_block=settings.attempts_per_block,
    )
    schema = config.feature_schema
    if condition.drop_feature is not None:
        schema = drop_feature(schema, condition.drop_feature)
    return replace(
        config,
        run_id=f"{experiment_id}/{track}/{condition.name}/seed-{seed}",
        feature_schema=schema,
        critic_mode=condition.critic_mode,
    )


def is_calibrated(condition: Condition, track: Track) -> bool:
    """Whether the run starts with the seed's calibration. Frozen runs never do."""
    return condition.calibrated and track == "online"


def _parse(path: Path, sha256: str, declared: Mapping[str, Any]) -> EvalSettings:
    _check_keys("the config", declared, _TOP_KEYS)
    version = declared["schema_version"]
    if type(version) is not int or version != _SCHEMA_VERSION:
        raise ValidationError(f"schema_version must be {_SCHEMA_VERSION}, got {version!r}")
    seeds = _table(declared, "seeds", {"bandwidth", "frozen_store", "rehearsal", "final"})
    bandwidth = _table(
        declared, "bandwidth", {"grid", "min_median_support"}, {"value", "selection_sha256"}
    )
    store = _table(declared, "frozen_store", {"path", "records"}, {"sha256"})
    bootstrap = _table(declared, "bootstrap", {"resamples", "seed"})
    matte = _table(declared, "matte_check", {"max_success_loss", "max_extra_steps"})
    _check_budget(_table(declared, "budget", _BUDGET_KEYS))

    groups = {name: _seeds(name, seeds[name]) for name in ("bandwidth", "frozen_store", "final")}
    groups["rehearsal"] = _seeds("rehearsal", [seeds["rehearsal"]])
    used = [seed for group in groups.values() for seed in group]
    if len(set(used)) != len(used):
        raise ValidationError("a seed must not be repeated or belong to two seed groups")

    grid = tuple(_positive("bandwidth grid", value) for value in _list("grid", bandwidth["grid"]))
    if len(set(grid)) != len(grid):
        raise ValidationError(f"bandwidth grid values must be unique, got {grid}")
    if ("value" in bandwidth) != ("selection_sha256" in bandwidth):
        raise ValidationError("bandwidth value and selection_sha256 must be set together")
    value = _positive("bandwidth value", bandwidth["value"]) if "value" in bandwidth else None
    if value is not None and value not in grid:
        raise ValidationError(f"bandwidth value {value} is not in the grid {grid}")

    conditions = tuple(_condition(table) for table in _list("condition", declared["condition"]))
    if len({condition.name for condition in conditions}) != len(conditions):
        raise ValidationError("condition names must be unique")
    if not any(c.name == "base" and "online" in c.tracks for c in conditions):
        raise ValidationError("every run is compared with an online condition named base")

    return EvalSettings(
        path=path,
        sha256=sha256,
        experiment_id=checked_text("experiment_id", declared["experiment_id"]),
        regimes=Path(checked_text("regimes", declared["regimes"])),
        preregistration=Path(checked_text("preregistration", declared["preregistration"])),
        attempts_per_block=checked_int(
            "attempts_per_block", declared["attempts_per_block"], least=1
        ),
        bandwidth_seeds=groups["bandwidth"],
        frozen_store_seeds=groups["frozen_store"],
        rehearsal_seed=groups["rehearsal"][0],
        final_seeds=groups["final"],
        bandwidth_grid=grid,
        min_median_support=_positive("min_median_support", bandwidth["min_median_support"]),
        bandwidth=value,
        selection_sha256=_optional_sha256(bandwidth, "selection_sha256"),
        frozen_store_path=Path(checked_text("frozen_store path", store["path"])),
        frozen_store_records=checked_int("frozen_store records", store["records"], least=1),
        frozen_store_sha256=_optional_sha256(store, "sha256"),
        bootstrap_resamples=checked_int("bootstrap resamples", bootstrap["resamples"], least=1),
        bootstrap_seed=checked_int("bootstrap seed", bootstrap["seed"], least=0),
        max_success_loss=_not_negative("max_success_loss", matte["max_success_loss"]),
        max_extra_steps=_not_negative("max_extra_steps", matte["max_extra_steps"]),
        conditions=conditions,
    )


def _condition(table: object) -> Condition:
    if not isinstance(table, dict):
        raise ValidationError(f"a condition must be a table, got {table!r}")
    _check_keys("a condition", table, _CONDITION_KEYS, _ABLATION_KEYS)
    name = checked_text("condition name", table["name"])
    if "/" in name:
        raise ValidationError(f"condition name {name!r} must not contain a slash")
    _check_choice(f"{name} variant", table["variant"], get_args(Variant))
    tracks = _list(f"{name} tracks", table["tracks"])
    for track in tracks:
        _check_choice(f"{name} track", track, get_args(Track))
    if len(set(tracks)) != len(tracks):
        raise ValidationError(f"{name} repeats a track")
    if table["variant"] in VARIANTS_WITHOUT_MEMORY:
        if "frozen" in tracks:
            raise ValidationError(f"{name} uses no memory, so it has no frozen track")
        if _ABLATION_KEYS & set(table):
            raise ValidationError(f"{name} uses no memory, so it takes no ablation field")
    for key in ("calibrated", "shuffle_outcomes"):
        if key in table and not isinstance(table[key], bool):
            raise ValidationError(f"{name} {key} must be true or false, got {table[key]!r}")
    if "critic_mode" in table:
        _check_choice(f"{name} critic_mode", table["critic_mode"], get_args(CriticMode))
    if "drop_feature" in table:
        _check_choice(f"{name} drop_feature", table["drop_feature"], _DROPPABLE)
    values: dict[str, Any] = table | {"tracks": tuple(tracks)}
    return Condition(**values)


def _check_budget(budget: Mapping[str, Any]) -> None:
    defaults = {field.name: field.default for field in fields(MemoryConfig)}
    for name, value in budget.items():
        if isinstance(value, bool) or value != defaults[name]:
            raise ValidationError(f"budget {name} must be {defaults[name]}, got {value!r}")


def _check_keys(
    name: str,
    actual: Collection[str],
    required: Collection[str],
    optional: Collection[str] = frozenset(),
) -> None:
    missing = sorted(set(required) - set(actual))
    unknown = sorted(set(actual) - set(required) - set(optional))
    if missing or unknown:
        raise ValidationError(f"{name}: missing keys {missing}, unknown keys {unknown}")


def _table(
    declared: Mapping[str, Any],
    name: str,
    required: Collection[str],
    optional: Collection[str] = frozenset(),
) -> dict[str, Any]:
    table = declared[name]
    if not isinstance(table, dict):
        raise ValidationError(f"{name} must be a table, got {table!r}")
    _check_keys(name, table, required, optional)
    return table


def _list(name: str, value: object) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ValidationError(f"{name} must be a non-empty list, got {value!r}")
    return value


def _seeds(name: str, value: object) -> tuple[int, ...]:
    return tuple(checked_int(f"{name} seed", s, least=0) for s in _list(f"{name} seeds", value))


def _positive(name: str, value: object) -> float:
    number = finite_number(name, value)
    if number <= 0:
        raise ValidationError(f"{name} must be positive, got {number}")
    return number


def _not_negative(name: str, value: object) -> float:
    number = finite_number(name, value)
    if number < 0:
        raise ValidationError(f"{name} must not be negative, got {number}")
    return number


def _optional_sha256(table: Mapping[str, Any], name: str) -> str | None:
    if name not in table:
        return None
    value = checked_text(name, table[name])
    if _SHA256.fullmatch(value) is None:
        raise ValidationError(f"{name} must be 64 lower-case hex digits, got {value!r}")
    return value


def _check_choice(name: str, value: object, allowed: Sequence[str]) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise ValidationError(f"{name} must be one of {tuple(allowed)}, got {value!r}")
