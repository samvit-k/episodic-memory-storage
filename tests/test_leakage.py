"""Checklist 4.1: types, config, and no hidden, outcome or future data in keys, evidence or scores.

Contract: the unpublished M4 specification.
"""

import dataclasses
import hashlib
import json
import math
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from memory_helpers import (
    MEMORY_VARIANTS,
    Attempt,
    calibration_attempts,
    execute,
    fill,
    lift_candidate,
    lift_candidates,
    lift_context,
    make_config,
    make_metadata,
    make_outcome,
    make_trajectory,
    random_attempts,
    rows,
)

from episodic_memory import (
    Candidate,
    Context,
    EpisodicMemory,
    FeatureGroup,
    FeatureKind,
    FeatureSchema,
    HiddenFieldError,
    MemoryConfig,
    NumericFeature,
    Outcome,
    ValidationError,
)
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.core.evidence import build_evidence
from episodic_memory.core.types import Neighbor, check_not_hidden
from episodic_memory.storage.sqlite_store import SqliteStore

Calibrated = Callable[[str], tuple[Path, MemoryConfig]]

HIDDEN_NAMES = [
    "hidden_regime",
    "regime",
    "cube_friction",
    "mass_kg",
    "Cube_Mass_Kg",
    "inertia_zz",
    "cube_size_m",
    "outcome",
    "last_failure",
    "return_value",
    "reward",
    "trajectory_path",
    "future_pose",
]
OPEN_NAMES = ["massive_x", "resized", "returned_m", "lift_height_m", "frictionless", "finish"]

# --- Names ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", HIDDEN_NAMES)
def test_hidden_names_are_rejected_everywhere(name: str) -> None:
    context, candidate = lift_context(), lift_candidate("standard_0")
    with pytest.raises(HiddenFieldError):
        check_not_hidden(["rel_x_m", name])
    with pytest.raises(HiddenFieldError):
        dataclasses.replace(context, numeric={**context.numeric, name: 0.1})
    with pytest.raises(HiddenFieldError):
        dataclasses.replace(context, categorical={"finish": "matte", name: "x"})
    with pytest.raises(HiddenFieldError):
        dataclasses.replace(candidate, params={**candidate.params, name: 0.1})


@pytest.mark.parametrize("name", ["cube_mass_kg", "hidden_regime", "Outcome"])
def test_a_hidden_field_cannot_be_declared_in_a_schema(name: str) -> None:
    def numeric(kind: FeatureKind) -> FeatureGroup:
        return FeatureGroup(name="g", kind=kind, weight=1.0, features=(NumericFeature(name, 0, 1),))

    def schema(group: FeatureGroup | None, context_only: tuple[str, ...] = ()) -> FeatureSchema:
        groups = LIFT_FEATURE_SCHEMA.groups + ((group,) if group else ())
        return FeatureSchema(
            version="x", groups=groups, history_length=5, context_only=context_only
        )

    with pytest.raises(HiddenFieldError):
        schema(numeric(FeatureKind.NUMERIC))
    with pytest.raises(HiddenFieldError):
        schema(numeric(FeatureKind.PARAMETER))
    with pytest.raises(HiddenFieldError):
        schema(
            FeatureGroup(
                name="g", kind=FeatureKind.CATEGORICAL, weight=1.0, field=name, values=("a", "b")
            )
        )
    with pytest.raises(HiddenFieldError):
        schema(None, (name,))


@pytest.mark.parametrize("name", OPEN_NAMES)
def test_only_whole_tokens_count_as_hidden(name: str) -> None:
    check_not_hidden([name])


@pytest.mark.parametrize("extra", ["cube_z_m", "rel_z_m", "table_height_m"])
def test_undeclared_names_are_rejected_by_rerank(tmp_path: Path, extra: str) -> None:
    """Cube z would reveal the hidden cube size (R2), though its name is innocent."""
    memory = EpisodicMemory.open(tmp_path / "memory.db", make_config("graph"))
    context, candidates = lift_context(), lift_candidates()
    wide = dataclasses.replace(context, numeric={**context.numeric, extra: 0.8})
    with pytest.raises(ValidationError):
        memory.rerank(wide, candidates)
    tagged = dataclasses.replace(context, categorical={"finish": "matte", "note": "x"})
    with pytest.raises(ValidationError):
        memory.rerank(tagged, candidates)
    last = dataclasses.replace(candidates[-1], params={**candidates[-1].params, extra: 0.8})
    with pytest.raises(ValidationError):
        memory.rerank(context, (*candidates[:-1], last))


def test_missing_names_are_rejected() -> None:
    encoder = FeatureEncoder(LIFT_FEATURE_SCHEMA)
    context, candidate = lift_context(), lift_candidate("standard_0")
    for name in context.numeric:  # the five that are stored but not encoded are required too
        fewer = {key: value for key, value in context.numeric.items() if key != name}
        partial = dataclasses.replace(context, numeric=fewer)
        with pytest.raises(ValidationError):
            encoder.encode(partial, candidate)
    with pytest.raises(ValidationError):
        encoder.encode(dataclasses.replace(context, categorical={}), candidate)
    for name in candidate.params:
        fewer = {key: value for key, value in candidate.params.items() if key != name}
        with pytest.raises(ValidationError):
            encoder.encode(context, dataclasses.replace(candidate, params=fewer))


# --- Types ---------------------------------------------------------------------------------------


def test_types_copy_and_freeze_their_mappings() -> None:
    numeric = {"b": 1.0, "a": 2.0}
    context = Context(numeric, {"finish": "matte"}, ("success",))
    numeric["a"] = 9.0
    assert dict(context.numeric) == {"a": 2.0, "b": 1.0}
    assert list(context.numeric) == ["a", "b"]
    with pytest.raises(TypeError):
        context.numeric["a"] = 9.0  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        context.recent_outcomes = ()  # type: ignore[misc]


@pytest.mark.parametrize(
    "changes",
    [
        {"base_score": 1.01},
        {"base_score": -0.01},
        {"base_score": math.nan},
        {"base_score": True},
        {"base_rank": 0},
        {"base_rank": True},
        {"schema_version": "candidate-2"},
    ],
)
def test_bad_candidates_are_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        dataclasses.replace(lift_candidate("standard_0"), **changes)


def test_bad_context_version_is_rejected() -> None:
    with pytest.raises(ValidationError):
        dataclasses.replace(lift_context(), schema_version="context-2")


def test_outcome_failure_type_must_match_the_label() -> None:
    measurements = {"grasp_established": True, "hold_steps": 3}
    assert dict(Outcome("success", None, 0.9, measurements).measurements) == {
        "grasp_established": 1.0,
        "hold_steps": 3.0,
    }
    for label, failure in (("success", "timeout"), ("timeout", None)):
        with pytest.raises(ValidationError):
            Outcome(label, failure, 0.0, measurements)
    for value in (math.nan, math.inf, True):
        with pytest.raises(ValidationError):
            Outcome("success", None, value, measurements)
    with pytest.raises(ValidationError):
        Outcome("success", None, 0.9, {"max_cube_height_m": math.nan})


def test_a_neighbor_reveals_no_more_than_the_contract() -> None:
    assert [field.name for field in dataclasses.fields(Neighbor)] == [
        "decision_id",
        "distance",
        "action_family",
        "succeeded",
        "return_value",
    ]


# --- Config --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"variant": "hybrid"},
        {"critic_mode": "both"},
        {"run_id": ""},
        {"experiment_id": ""},
        {"seed_records": 17},
        {"seed_records": 0},
        {"max_evidence_records": 0},
        {"path_decay": 0.0},
        {"path_decay": 1.01},
        {"evidence_weight_cap": 0.0},
        {"min_support": 0.0},
        {"min_support": -1.0},
        {"bandwidth": None},
        {"bandwidth": 0.0},
        {"bandwidth": -0.5},
        {"bandwidth": math.nan},
        {"bandwidth": math.inf},
    ],
)
def test_bad_configs_are_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_config("graph", **changes)


def test_bandwidth_has_no_default_and_is_refused_without_memory() -> None:
    field = {f.name: f for f in dataclasses.fields(MemoryConfig)}["bandwidth"]
    assert field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
    for variant in ("base", "finish_rule"):
        assert not make_config(variant).uses_memory
        with pytest.raises(ValidationError):
            make_config(variant, bandwidth=0.5)
    assert all(make_config(variant).uses_memory for variant in MEMORY_VARIANTS)


def test_config_defaults_are_the_frozen_budget_and_thresholds() -> None:
    config = make_config("graph")
    assert (config.max_evidence_records, config.seed_records) == (16, 8)
    assert (config.evidence_weight_cap, config.path_decay) == (8.0, 0.5)
    assert (config.return_weight, config.risk_weight) == (0.7, 0.9)
    assert (config.min_support, config.min_margin, config.max_conflict) == (3.0, 0.08, 0.25)
    assert (config.critic_mode, config.critic_version, config.schema_version) == (
        "combined",
        "critic-1",
        1,
    )


def test_config_json_holds_every_field_and_version() -> None:
    config = make_config("graph")
    text = config.to_json()
    loaded = json.loads(text)
    assert set(loaded) == {field.name for field in dataclasses.fields(MemoryConfig)} | {
        "context_schema_version",
        "candidate_schema_version",
        "graph_facts_version",
        "audit_schema_version",
    }
    assert loaded["graph_facts_version"] == "graph-1"
    assert loaded["audit_schema_version"] == "audit-1"
    assert text == json.dumps(loaded, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert config.config_hash == hashlib.sha256(text.encode()).hexdigest()


def test_any_config_change_changes_the_hash() -> None:
    groups = LIFT_FEATURE_SCHEMA.groups
    reweighted = (dataclasses.replace(groups[0], weight=1.5), *groups[1:])
    changes: list[dict[str, Any]] = [
        {},
        {"variant": "flat"},
        {"seed": 8},
        {"bandwidth": 0.75},
        {"min_margin": 0.09},
        {"critic_mode": "risk_only"},
        {"software_versions": {"mujoco": "3.3.1"}},
        {"feature_schema": dataclasses.replace(LIFT_FEATURE_SCHEMA, groups=reweighted)},
    ]
    assert len({make_config(**change).config_hash for change in changes}) == len(changes)
    assert make_config("graph").config_hash == make_config("graph").config_hash


# --- Hidden values and stored data ---------------------------------------------------------------


def blobs(path: Path) -> list[bytes]:
    return [r["vector_blob"] for r in rows(path, "SELECT * FROM decisions ORDER BY decision_id")]


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_eval_metadata_changes_nothing_the_agent_sees(tmp_path: Path, variant: str) -> None:
    config = make_config(variant)
    attempts = calibration_attempts()
    ranked, paths = [], []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.db"
        memory = EpisodicMemory.open(path, config)
        metadata = [
            make_metadata()
            if name == "a"
            else make_metadata(
                episode_id=f"other-{index}",
                block_index=index,
                phase="block",
                hidden_regime="glossy" if index % 2 else "matte",
                hidden_friction=0.1 * index,
                hidden_mass_kg=1.0 + index,
                hidden_cube_size_m=0.02 + 0.001 * index,
            )
            for index in range(len(attempts))
        ]
        fill(memory, attempts, metadata=metadata)
        paths.append(path)
        ranked.append(memory.rerank(lift_context("glossy"), lift_candidates()))
    assert blobs(paths[0]) == blobs(paths[1])
    assert ranked[0].override  # so the comparison covers evidence that decides something
    assert ranked[0] == ranked[1]  # context, evidence, scores and paths; latency is excluded


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_altering_hidden_columns_in_a_stored_database_changes_nothing(
    calibrated: Calibrated, tmp_path: Path, variant: str
) -> None:
    path, config = calibrated(variant)
    copy = tmp_path / "altered.db"
    shutil.copy(path, copy)
    execute(
        copy,
        """UPDATE decisions SET phase = 'x' || decision_id, block_index = 100 - decision_id,
           hidden_regime = CASE finish WHEN 'matte' THEN 'glossy' ELSE 'matte' END,
           hidden_friction = decision_id * 0.1, hidden_mass_kg = 50.0 - decision_id,
           hidden_cube_size_m = decision_id * 0.01""",
    )
    for finish in ("matte", "glossy"):
        context = lift_context(finish)
        expected = EpisodicMemory.open(path, config).rerank(context, lift_candidates())
        assert expected.evidence_ids
        assert EpisodicMemory.open(copy, config).rerank(context, lift_candidates()) == expected


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_rerank_never_reads_a_hidden_column(
    calibrated: Calibrated, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """SQLite's authorizer reports each column a statement reads, so SELECT * is caught too."""
    path, config = calibrated(variant)
    read: set[str] = set()
    connect = sqlite3.connect

    def authorize(action: int, table: str | None, column: str | None, *_: Any) -> int:
        if action == sqlite3.SQLITE_READ and table == "decisions":
            read.add(str(column))
        return sqlite3.SQLITE_OK

    def watched(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = connect(*args, **kwargs)
        connection.set_authorizer(authorize)
        return connection

    monkeypatch.setattr(sqlite3, "connect", watched)
    EpisodicMemory.open(path, config).rerank(lift_context("glossy"), lift_candidates())
    assert "vector_blob" in read, "the watch saw nothing, so it proves nothing"
    banned = {"seed", "phase", "block_index", "created_at"}
    assert not {column for column in read if column in banned or column.startswith("hidden_")}


def test_an_attempts_own_outcome_and_trajectory_do_not_reach_its_key(tmp_path: Path) -> None:
    keys = []
    for name, outcome, scale in (
        ("a", make_outcome("success", 0.99), 1.0),
        ("b", make_outcome("drop_after_lift", -0.2), 7.0),
    ):
        path = tmp_path / f"{name}.db"
        memory = EpisodicMemory.open(path, make_config("graph"))
        ranked = memory.rerank(lift_context("glossy"), lift_candidates())
        memory.record(ranked, outcome, make_trajectory(scale))
        keys += blobs(path)
    assert len(keys) == 2 and keys[0] == keys[1]


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_later_records_do_not_change_evidence_at_an_earlier_cutoff(
    tmp_path: Path, variant: str
) -> None:
    path, config = tmp_path / "memory.db", make_config(variant, bandwidth=1.0)
    memory = EpisodicMemory.open(path, config)
    context, candidate = lift_context("glossy"), lift_candidate("standard_0")
    query = FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(context, candidate)
    fill(memory, random_attempts(11, 45, ("standard",)))

    def evidence(store: SqliteStore, cutoff: int) -> Any:
        return build_evidence(
            query, context, candidate, cutoff=cutoff, vectors=store, graph=store, config=config
        )

    store = SqliteStore(path, config)
    before = evidence(store, 45)
    assert len(before.records) == 16
    # The later records are exact repeats of the query, so any that got through would rank first.
    fill(memory, [Attempt(context, candidate, make_outcome("slip_during_lift"))] * 12)
    assert evidence(store, 45) == before
    assert evidence(SqliteStore(path, config), 45) == before
    assert evidence(store, 57) != before


def test_no_hidden_value_reaches_the_graph_or_the_audit(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    memory = EpisodicMemory.open(path, make_config("graph"))
    metadata = make_metadata(
        phase="SENTINELPHASE",
        hidden_regime="SENTINELREGIME",
        hidden_friction=0.31415926,
        hidden_mass_kg=1.27182818,
        hidden_cube_size_m=0.02161803,
    )
    attempts = calibration_attempts()[:12]
    fill(memory, attempts, candidates=lift_candidates(), metadata=[metadata] * len(attempts))
    sentinels = ("SENTINEL", "0.31415926", "1.27182818", "0.02161803")
    stored = rows(path, "SELECT * FROM decisions")
    assert all(any(s in str(value) for value in stored[0].values()) for s in sentinels)
    agent_side = [
        {k: v for k, v in row.items() if k != "phase" and not k.startswith("hidden_")}
        for row in stored
    ]
    for table in ("graph_nodes", "graph_edges", "audit_entries", "runs"):
        agent_side += rows(path, f"SELECT * FROM {table}")
    for row in agent_side:
        for column, value in row.items():
            assert not any(s in str(value) for s in sentinels), column


def test_an_earlier_outcome_does_change_scores(tmp_path: Path) -> None:
    """The opposite check: outcomes of earlier records are the evidence, not leakage."""
    context, candidate = lift_context(), lift_candidate("standard_0")
    finals = []
    for name, label in (("a", "success"), ("b", "slip_during_lift")):
        memory = EpisodicMemory.open(tmp_path / f"{name}.db", make_config("graph"))
        fill(memory, [Attempt(context, candidate, make_outcome(label))])
        ranked = memory.rerank(context, lift_candidates())
        finals.append(next(s.final_score for s in ranked.candidates if s.candidate == candidate))
    assert finals == pytest.approx([1.0 + 0.7 * 0.98, 1.0 - 0.9])


def test_a_candidate_is_built_only_from_pre_action_fields() -> None:
    names = [field.name for field in dataclasses.fields(Candidate)]
    assert names == [
        "candidate_id",
        "action_family",
        "params",
        "base_score",
        "base_rank",
        "schema_version",
    ]
