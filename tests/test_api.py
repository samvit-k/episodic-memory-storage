"""Checklist 4.7: EpisodicMemory.open, rerank and record.

Contract: the signatures in docs/plans/v1-plan.md and the unpublished M4 specification.
"""

import dataclasses
import inspect
import json
import math
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from memory_helpers import (
    MEMORY_VARIANTS,
    WEIGHTS,
    calibration_attempts,
    file_hashes,
    fill,
    lift_candidates,
    lift_context,
    make_config,
    make_outcome,
    make_trajectory,
    reference_evidence,
    rows,
)

import episodic_memory
from episodic_memory import (
    Candidate,
    ConfigMismatchError,
    Context,
    EpisodicMemory,
    FallbackReason,
    MemoryConfig,
    RankedCandidates,
    SelectionError,
    SelectorSource,
    StaleRankingError,
    ValidationError,
)
from episodic_memory.storage.sqlite_store import check_store

Calibrated = Callable[[str], tuple[Path, MemoryConfig]]

# --- Surface -------------------------------------------------------------------------------------


def test_exports() -> None:
    for name in (
        *("EpisodicMemory", "MemoryConfig", "FeatureSchema", "FeatureGroup", "FeatureKind"),
        *("NumericFeature", "Context", "Candidate", "Outcome", "EvalMetadata", "SelectorSource"),
        *("FallbackReason", "RankedCandidates", "ScoredCandidate", "EpisodicMemoryError"),
        *("ValidationError", "HiddenFieldError", "SelectionError", "SchemaMismatchError"),
        *("ConfigMismatchError", "StaleRankingError", "StorageError"),
    ):
        assert hasattr(episodic_memory, name), name
    assert episodic_memory.__version__ == "0.1.0"
    assert issubclass(ValidationError, ValueError) and issubclass(SelectionError, ValidationError)
    assert not issubclass(StaleRankingError, ValidationError)


def test_public_methods_and_signatures() -> None:
    public = [name for name in vars(EpisodicMemory) if not name.startswith("_")]
    assert sorted(public) == ["open", "record", "rerank"]

    def shape(function: Any) -> list[tuple[str, str, Any]]:
        return [
            (p.name, p.kind.name, p.default)
            for p in inspect.signature(function).parameters.values()
            if p.name != "self"
        ]

    positional, keyword, none = "POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY", inspect.Parameter.empty
    assert isinstance(vars(EpisodicMemory)["open"], classmethod)
    assert shape(EpisodicMemory.open) == [("path", positional, none), ("config", positional, none)]
    assert shape(EpisodicMemory.rerank) == [
        ("context", positional, none),
        ("candidates", positional, none),
    ]
    assert shape(EpisodicMemory.record) == [
        ("ranked", positional, none),
        ("outcome", positional, none),
        ("trajectory", positional, none),
        ("executed_candidate_id", keyword, None),
        ("selector_source", keyword, None),
        ("eval_metadata", keyword, None),
    ]


# --- rerank --------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_rerank_returns_every_field_and_the_expected_numbers(
    calibrated: Calibrated, glossy: Context, candidates: tuple[Candidate, ...], variant: str
) -> None:
    """Component 17, with scores recomputed from the attempts by the reference model."""
    path, config = calibrated(variant)
    ranked = EpisodicMemory.open(path, config).rerank(glossy, candidates)
    stored = dict(enumerate(calibration_attempts(), start=1))
    expected = {}
    for candidate in candidates:
        records = reference_evidence(stored, glossy, candidate, variant, 0.5)
        support = math.fsum(r.weight for r in records)
        outcomes = [(r.weight, stored[r.decision_id].outcome) for r in records]
        value = math.fsum(w * min(max(o.return_value, 0.0), 1.0) for w, o in outcomes) / support
        risk = math.fsum(w for w, o in outcomes if o.label != "success") / support
        expected[candidate.candidate_id] = (
            candidate.base_score + 0.7 * value - 0.9 * risk,
            support,
            math.sqrt(risk * (1 - risk) / support),
            tuple(r.decision_id for r in records),
        )
    for scored in ranked.candidates:
        final, support, uncertainty, ids = expected[scored.candidate.candidate_id]
        assert scored.final_score == pytest.approx(final, abs=1e-9)
        assert scored.support == pytest.approx(support, abs=1e-9)
        assert scored.uncertainty == pytest.approx(uncertainty, abs=1e-6)
        assert tuple(r.decision_id for r in scored.evidence.records) == ids
        assert scored.candidate in candidates

    order = [(-s.final_score, s.candidate.base_rank) for s in ranked.candidates]
    assert len(order) == 12 and order == sorted(order)
    # On glossy every fast grasp slipped and cautious succeeded.
    final, support, uncertainty, ids = expected["cautious_0"]
    assert ranked.context == glossy
    assert ranked.base_candidate_id == "standard_0"
    assert ranked.selected_candidate_id == ranked.selected.candidate.candidate_id == "cautious_0"
    assert ranked.override is True and ranked.fallback_reason is None
    assert ranked.margin == pytest.approx(final - expected["standard_0"][0], abs=1e-9)
    assert ranked.margin > 0.08 and support >= 3
    assert ranked.support == pytest.approx(support, abs=1e-9)
    assert ranked.uncertainty == pytest.approx(uncertainty, abs=1e-6)
    assert ranked.evidence_ids == ids
    assert ranked.graph_paths == ranked.selected.evidence.graph_paths
    assert bool(ranked.graph_paths) is (variant == "graph")
    assert ranked.as_of_decision_id == 64
    assert ranked.config_hash == config.config_hash
    assert ranked.latency_ms > 0


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_matte_stays_on_the_standard_grasp(
    calibrated: Calibrated, matte: Context, candidates: tuple[Candidate, ...], variant: str
) -> None:
    ranked = EpisodicMemory.open(*calibrated(variant)).rerank(matte, candidates)
    assert ranked.selected_candidate_id == "standard_0"
    assert not ranked.override and ranked.fallback_reason is None


def test_far_evidence_abstains(tmp_path: Path, candidates: tuple[Candidate, ...]) -> None:
    """Glossy records against a matte query: d² >= 2, so at h = 0.25 each weight is <= exp(-16)."""
    memory = EpisodicMemory.open(tmp_path / "memory.db", make_config("graph", bandwidth=0.25))
    fill(memory, calibration_attempts()[32:])
    ranked = memory.rerank(lift_context("matte"), candidates)
    assert ranked.fallback_reason is FallbackReason.LOW_SUPPORT
    assert ranked.selected_candidate_id == "standard_0" and not ranked.override
    assert 0 < ranked.support <= 16 * math.exp(-16)


def test_rerank_is_repeatable_and_writes_nothing(
    calibrated: Calibrated, glossy: Context, candidates: tuple[Candidate, ...]
) -> None:
    path, config = calibrated("graph")
    memory = EpisodicMemory.open(path, config)
    before = file_hashes(path.parent)
    first = memory.rerank(glossy, candidates)
    assert memory.rerank(glossy, candidates) == first
    assert memory.rerank(glossy, candidates[::-1]) == first  # input order does not matter
    assert file_hashes(path.parent) == before
    assert EpisodicMemory.open(path, config).rerank(glossy, candidates) == first


def test_bad_candidate_sets_are_rejected(tmp_path: Path, candidates: tuple[Candidate, ...]) -> None:
    replace = dataclasses.replace
    first, second, *_ = candidates
    outside = replace(first, params={**first.params, "lift_speed_m": 0.06})
    bad_sets: dict[str, list[Candidate]] = {
        "empty": [],
        "duplicate ID": [first, replace(second, candidate_id=first.candidate_id)],
        "repeated rank": [first, replace(second, base_rank=1)],
        "gap in the ranks": [first, replace(second, base_rank=3)],
        "no rank 1": [replace(first, base_rank=2), replace(second, base_rank=3)],
        "score rises with rank": [replace(first, base_score=0.5), second],
        "last one out of range": [first, replace(outside, candidate_id="x", base_rank=2)],
    }
    # Base uses no memory, but still validates and encodes every candidate.
    for variant in ("base", "graph"):
        memory = EpisodicMemory.open(tmp_path / f"{variant}.db", make_config(variant))
        for name, bad in bad_sets.items():
            with pytest.raises(ValidationError):
                memory.rerank(lift_context(), bad)
                pytest.fail(f"{variant} accepted: {name}")
        level = [first, replace(second, base_score=first.base_score)]
        assert memory.rerank(lift_context(), level).selected_candidate_id == first.candidate_id


@pytest.mark.parametrize("variant", ["base", "finish_rule"])
def test_variants_without_memory_never_override(tmp_path: Path, variant: str) -> None:
    path, config = tmp_path / "memory.db", make_config(variant)
    memory = EpisodicMemory.open(path, config)
    fill(memory, calibration_attempts(), candidates=lift_candidates())
    ranked = memory.rerank(lift_context("glossy"), lift_candidates())
    assert ranked.selected_candidate_id == "standard_0" and not ranked.override
    assert ranked.fallback_reason is FallbackReason.MEMORY_DISABLED
    assert [(s.candidate, s.final_score) for s in ranked.candidates] == [
        (c, c.base_score) for c in lift_candidates()
    ]
    assert ranked.evidence_ids == ranked.graph_paths == ()
    assert (ranked.support, ranked.margin, ranked.uncertainty) == (0.0, 0.0, None)
    # The finish-rule baseline chooses outside the library and records its choice as a rule.
    decision_id = memory.record(
        ranked,
        make_outcome(),
        make_trajectory(),
        executed_candidate_id="cautious_0",
        selector_source="rule",
    )
    row = rows(path, "SELECT * FROM decisions WHERE decision_id = ?", [decision_id])[0]
    assert (row["candidate_id"], row["selector_source"], row["override"]) == (
        "cautious_0",
        "rule",
        0,
    )
    assert check_store(path, config) == ()


# --- record --------------------------------------------------------------------------------------

FREE = ("calibration", "exploration", "rule")
UNKNOWN = ("", "Memory", "random", "None")


@pytest.mark.parametrize("override", [True, False])
def test_selector_source_table(calibrated: Calibrated, override: bool) -> None:
    path, config = calibrated("graph")
    memory = EpisodicMemory.open(path, config)
    context = lift_context("glossy" if override else "matte")
    default = "memory" if override else "base"
    wrong = "base" if override else "memory"

    def rank() -> RankedCandidates:
        ranked = memory.rerank(context, lift_candidates())
        assert ranked.override is override
        return ranked

    ranked = rank()
    other = "yaw_1"
    assert ranked.selected_candidate_id != other
    rejected: list[tuple[str | None, str | None]] = [
        *((None, source) for source in (wrong, *UNKNOWN)),
        *((ranked.selected_candidate_id, source) for source in (wrong, *UNKNOWN)),
        *((other, source) for source in (None, "base", "memory", *UNKNOWN)),
        *(("standard_9", source) for source in (None, "calibration")),
        ("", None),
    ]
    before = file_hashes(path.parent)
    for executed, source in rejected:
        with pytest.raises(SelectionError):
            memory.record(
                ranked,
                make_outcome(),
                make_trajectory(),
                executed_candidate_id=executed,
                selector_source=source,
            )
            pytest.fail(f"accepted {executed!r} with {source!r}")
    assert file_hashes(path.parent) == before

    accepted: list[tuple[str | None, SelectorSource | str | None, str]] = [
        (None, None, default),
        (ranked.selected_candidate_id, None, default),
        (None, default, default),
        (None, SelectorSource(default), default),
        *((None, source, source) for source in FREE),
        *((other, source, source) for source in FREE),
        (other, SelectorSource.CALIBRATION, "calibration"),
    ]
    for executed, source, stored in accepted:
        ranked = rank()  # each record makes the earlier ranking stale
        decision_id = memory.record(
            ranked,
            make_outcome(),
            make_trajectory(),
            executed_candidate_id=executed,
            selector_source=source,
        )
        decision = rows(path, "SELECT * FROM decisions WHERE decision_id = ?", [decision_id])[0]
        audit = rows(path, "SELECT * FROM audit_entries WHERE decision_id = ?", [decision_id])[0]
        chosen = executed or ranked.selected_candidate_id
        assert decision["candidate_id"] == audit["selected_candidate_id"] == chosen
        assert decision["selector_source"] == audit["selector_source"] == stored
        assert decision["override"] == audit["override"] == int(stored == "memory")
        assert audit["base_candidate_id"] == "standard_0"
    assert check_store(path, config) == ()


BAD_TRAJECTORIES: dict[str, Any] = {
    "empty": {},
    "not a mapping": [np.zeros(3)],
    "none": None,
    "empty name": {"": np.zeros(3)},
    "name is not a string": {1: np.zeros(3)},
    "list": {"x": [1.0, 2.0]},
    "object array": {"x": np.array([{}, None], dtype=object)},
    "object field": {"x": np.array([(1, None)], dtype=[("a", int), ("b", object)])},
    "bad one last": {"x": np.zeros(3), "y": 1.0},
}


@pytest.mark.parametrize("name", BAD_TRAJECTORIES)
def test_bad_trajectories_are_rejected_before_any_write(tmp_path: Path, name: str) -> None:
    memory = EpisodicMemory.open(tmp_path / "memory.db", make_config("graph"))
    ranked = memory.rerank(lift_context(), lift_candidates())
    before = file_hashes(tmp_path)
    with pytest.raises(ValidationError):
        memory.record(ranked, make_outcome(), BAD_TRAJECTORIES[name])
    assert file_hashes(tmp_path) == before


def test_a_ranking_is_recorded_at_most_once_and_only_while_current(tmp_path: Path) -> None:
    path, config = tmp_path / "memory.db", make_config("graph")
    memory = EpisodicMemory.open(path, config)
    twin = EpisodicMemory.open(path, config)
    other = EpisodicMemory.open(path, dataclasses.replace(config, run_id="other"))

    def rank(source: EpisodicMemory) -> RankedCandidates:
        return source.rerank(lift_context(), lift_candidates())

    def record(target: EpisodicMemory, ranked: RankedCandidates) -> int:
        return target.record(ranked, make_outcome(), make_trajectory())

    first, second = rank(memory), rank(memory)
    assert first.as_of_decision_id == 0
    assert record(memory, first) == 1
    before = file_hashes(tmp_path)
    for stale in (first, second):
        with pytest.raises(StaleRankingError):
            record(memory, stale)
    assert file_hashes(tmp_path) == before

    # A commit by another connection to the same run counts. One to another run does not.
    mine = rank(memory)
    assert record(twin, rank(twin)) == 2
    with pytest.raises(StaleRankingError):
        record(memory, mine)
    mine = rank(memory)
    assert record(other, rank(other)) == 3
    assert record(memory, mine) == 4
    assert check_store(path, config) == ()


def test_a_ranking_from_another_config_is_refused(tmp_path: Path) -> None:
    config = make_config("graph")
    memory = EpisodicMemory.open(tmp_path / "memory.db", config)
    other = EpisodicMemory.open(tmp_path / "other.db", dataclasses.replace(config, min_margin=0.0))
    ranked = other.rerank(lift_context(), lift_candidates())
    before = file_hashes(tmp_path)
    with pytest.raises(ConfigMismatchError):
        memory.record(ranked, make_outcome(), make_trajectory())
    assert file_hashes(tmp_path) == before


# --- Audit ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", MEMORY_VARIANTS)
def test_an_override_can_be_recomputed_from_the_database(
    calibrated: Calibrated, variant: str
) -> None:
    """Uses only the audit row, `decisions` and the frozen formulas."""
    path, config = calibrated(variant)
    memory = EpisodicMemory.open(path, config)
    decision_id = memory.record(
        memory.rerank(lift_context("glossy"), lift_candidates()), make_outcome(), make_trajectory()
    )
    decisions = {row["decision_id"]: row for row in rows(path, "SELECT * FROM decisions")}
    audit = rows(path, "SELECT * FROM audit_entries WHERE decision_id = ?", [decision_id])[0]
    executed = decisions[decision_id]
    assert (executed["selector_source"], executed["override"], audit["override"]) == (
        "memory",
        1,
        1,
    )

    def vector(row: dict[str, Any]) -> tuple[float, ...]:
        return struct.unpack("<22d", row["vector_blob"])

    scores = json.loads(audit["candidate_scores_json"])
    finals: dict[str, float] = {}
    supports: dict[str, float] = {}
    risks: dict[str, float] = {}
    for candidate in scores["candidates"]:
        name, support, value, risk = candidate["candidate_id"], 0.0, 0.0, 0.0
        raw = []
        for record in candidate["evidence"]:
            source = decisions[record["decision_id"]]
            assert source["decision_id"] < decision_id
            assert source["candidate_family"] == candidate["action_family"]
            support += record["weight"]
            value += record["weight"] * min(max(source["return_value"], 0.0), 1.0)
            risk += record["weight"] * (source["outcome"] != "success")
            similarity = math.exp(-(record["distance"] ** 2) / (2 * 0.5**2))
            raw.append(similarity * (0.25 if record["hops"] else 1.0))
            if name == executed["candidate_id"]:
                squares = zip(WEIGHTS, vector(executed), vector(source), strict=True)
                distance = math.sqrt(sum(w * (a - b) ** 2 for w, a, b in squares))
                assert record["distance"] == pytest.approx(distance, abs=1e-9)
        scale = min(1.0, 8.0 / sum(raw))
        weights = [record["weight"] for record in candidate["evidence"]]
        assert weights == pytest.approx([weight * scale for weight in raw], abs=1e-9)
        supports[name], risks[name] = support, risk / support
        finals[name] = candidate["base_score"] + 0.7 * value / support - 0.9 * risk / support
        assert candidate["final_score"] == pytest.approx(finals[name], abs=1e-9)

    supported = [name for name in finals if supports[name] >= 3]
    winner = max(supported, key=lambda name: finals[name])
    margin = finals[winner] - finals["standard_0"]
    uncertainty = math.sqrt(risks[winner] * (1 - risks[winner]) / supports[winner])
    assert supports["standard_0"] >= 3 and margin >= 0.08 and uncertainty <= 0.25
    assert winner == audit["selected_candidate_id"] == executed["candidate_id"] == "cautious_0"
    assert audit["base_candidate_id"] == "standard_0" and audit["fallback_reason"] is None
    assert audit["margin"] == pytest.approx(margin, abs=1e-9)
    assert audit["support"] == pytest.approx(supports[winner], abs=1e-9)
    assert scores["critic"]["winner_candidate_id"] == winner
    assert executed["final_score"] == pytest.approx(finals[winner], abs=1e-9)
