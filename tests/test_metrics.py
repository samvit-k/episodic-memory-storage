"""Checklist 6.1: metrics against hand calculations, the bootstrap, and the frozen config."""

import dataclasses
import hashlib
import json
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from eval_helpers import (
    ATTEMPT_COLUMNS,
    BUDGET,
    CONDITIONS,
    METRIC_NAMES,
    RUN_COLUMNS,
    TIMING_COLUMNS,
    config_content,
    reference_bootstrap,
    reference_metrics,
    write_config,
)
from lift_helpers import ROOT, SEED

from episodic_memory import MemoryConfig, ValidationError
from episodic_memory.evaluation import metrics
from episodic_memory.evaluation.metrics import (
    AttemptRow,
    Interval,
    RunRow,
    TimingRow,
    interval,
    paired_interval,
    run_metrics,
)
from episodic_memory.evaluation.settings import load_settings

S, SLIP, DROP, MISS = "success", "slip_during_lift", "drop_after_lift", "missed_grasp"

# --- A run by hand: four blocks of three ----------------------------------------------------------

BASE_OUTCOMES = (S, S, S, SLIP, SLIP, SLIP, S, S, DROP, SLIP, S, SLIP)
#            matte         glossy         matte          glossy
OUTCOMES = (S, S, MISS, SLIP, SLIP, S, S, S, DROP, DROP, S, SLIP)
OVERRIDES = (1, 2, 5, 9, 10)
SLIPS_BEFORE = (0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2)  # glossy slips recorded before the attempt
REASONS = {0: "low_support", 3: "low_margin", 4: "conflicting_evidence", 11: "base_low_support"}
RETURNS = {S: 0.98, SLIP: -0.12, DROP: -0.2, MISS: -0.1}


def attempt(index: int, outcome: str, **changes: Any) -> AttemptRow:
    block = index // 3 + 1
    values: dict[str, Any] = {
        "track": "online",
        "condition": "graph",
        "variant": "graph",
        "seed": SEED,
        "index": index,
        "block_index": block,
        "finish": "matte" if block in (1, 3) else "glossy",
        "condition_key": f"{index:016x}",
        "candidate_id": "standard_0",
        "candidate_family": "standard",
        "selector_source": "base",
        "override": False,
        "outcome": outcome,
        "return_value": RETURNS[outcome],
        "steps": 60 + index,
        "glossy_slip_before": 0,
        "winner_candidate_id": None,
        "fallback_reason": None,
        "support": 4.0,
        "margin": 0.0,
        "evidence_n": 0,
        "relevant_n": 0,
        "failure_hits": 0,
        "failure_possible": 0,
        "success_hits": 0,
        "success_possible": 0,
        "evidence_count": 0.0,
        "evidence_weight": 0.0,
        "retrieved_weight": 0.0,
        "filled_weight": 0.0,
        "capped_candidates": 0,
        "filled_n": 0,
        "filled_failures": 0,
        "evidence_key": "0" * 16,
        "audit_ok": True,
    }
    return AttemptRow(**(values | changes))


def graph_run() -> list[AttemptRow]:
    """Evidence appears in the last two attempts only, with different denominators."""
    evidence: dict[int, dict[str, Any]] = {
        10: {
            "evidence_n": 100,
            "relevant_n": 90,
            "failure_hits": 8,
            "failure_possible": 10,
            "success_hits": 1,
            "success_possible": 4,
            "evidence_count": 12.0,
            "evidence_weight": 6.0,
            "retrieved_weight": 5.4,
            "filled_weight": 0.6,
        },
        11: {
            "evidence_n": 300,
            "relevant_n": 30,
            "failure_hits": 1,
            "failure_possible": 30,
            "success_hits": 2,
            "success_possible": 2,
            "evidence_count": 6.0,
            "evidence_weight": 3.0,
            "retrieved_weight": 1.8,
            "filled_weight": 1.2,
        },
    }
    return [
        attempt(
            i,
            outcome,
            override=i in OVERRIDES,
            selector_source="memory" if i in OVERRIDES else "base",
            glossy_slip_before=SLIPS_BEFORE[i],
            fallback_reason=REASONS.get(i),
            **evidence.get(i, {}),
        )
        for i, outcome in enumerate(OUTCOMES)
    ]


def base_run(outcomes: tuple[str, ...] = BASE_OUTCOMES) -> list[AttemptRow]:
    names = {"condition": "base", "variant": "base", "fallback_reason": "memory_disabled"}
    return [
        attempt(i, outcome, glossy_slip_before=SLIPS_BEFORE[i], **names)
        for i, outcome in enumerate(outcomes)
    ]


def timing_rows(condition: str = "graph") -> list[TimingRow]:
    """1 to 12 ms per rerank and 10 to 120 ms per write, in an order that needs sorting."""
    return [
        TimingRow("online", condition, SEED, i, float((i * 5) % 12 + 1), 10.0 * ((i * 7) % 12 + 1))
        for i in range(12)
    ]


def run_row(condition: str = "graph") -> RunRow:
    values = {
        "track": "online",
        "condition": condition,
        "variant": condition,
        "seed": SEED,
        "run_id": "r",
        "config_hash": "h",
        "decisions": 76,  # 64 calibration and 12 online
        "audits_ok": 57,
        "issues": 0,
        "database_bytes": 1000,
        "trajectory_bytes": 234,
        "wall_s": 1.0,
        "peak_rss_bytes": 5,
    }
    return RunRow(**values)


EXPECTED = {
    # Successes at 0, 1, 5, 6, 7 and 10.
    "success_rate": 6 / 12,
    "success_matte": 4 / 6,
    "success_glossy": 2 / 6,
    "success_block_1": 2 / 3,
    "success_block_2": 1 / 3,
    "success_block_3": 2 / 3,
    "success_block_4": 1 / 3,
    # Slips at 3, 4 and 11. The first has no slip before it. The drop at 9 is no slip.
    "repeated_slips": 2,
    "repeated_slips_block_4": 1,
    "glossy_failures": 4,  # 3, 4, 9, 11
    "attempts_to_recovery": 1.5,  # position 2 in block 2 and 1 in block 4
    "recovery_censored_blocks": 0,
    # Six successes, three slips, two drops, one miss: 5.88 - 0.36 - 0.40 - 0.10 = 5.02.
    "return_mean": 5.02 / 12,
    "return_matte": (4 * 0.98 - 0.1 - 0.2) / 6,
    "return_glossy": (2 * 0.98 - 3 * 0.12 - 0.2) / 6,
    "steps_matte": 60 + (0 + 1 + 2 + 6 + 7 + 8) / 6,
    "override_rate": 5 / 12,
    # 1 neutral, 2 harmful, 5 correct, 9 neutral with both failing, 10 neutral.
    "correct_override_rate": 1 / 5,
    "harmful_override_rate": 1 / 5,
    # Base succeeds at 0, 1, 2, 6, 7 and 10, of which 1, 2 and 10 are overridden.
    "false_veto_rate": 3 / 6,
    "abstention_rate": 4 / 12,
    # Sums before the ratio. The mean of the two ratios would be 0.5, not 0.3.
    "retrieval_precision": 120 / 400,
    "failure_recall": 9 / 40,
    "success_recall": 3 / 6,
    "evidence_count": 18 / 12,
    "evidence_weight": 9 / 12,
    "filled_weight": 1.8 / 12,
    # Positions 0.50 * 11 = 5.5 and 0.95 * 11 = 10.45 among 1 to 12.
    "rerank_p50_ms": 6.5,
    "rerank_p95_ms": 11.45,
    "write_p50_ms": 65.0,
    "write_p95_ms": 114.5,
    "storage_bytes": 1234,
    "audit_completeness": 57 / 76,
}


def as_dicts(items: list[Any]) -> list[dict[str, Any]]:
    return [dataclasses.asdict(item) for item in items]


def assert_metrics(actual: dict[str, float | None], expected: dict[str, float | None]) -> None:
    assert list(actual) == list(METRIC_NAMES)
    for name in METRIC_NAMES:
        wanted = expected[name]
        if wanted is None:
            assert actual[name] is None, name
        else:
            assert actual[name] == pytest.approx(wanted, rel=1e-12, abs=1e-12), name


def test_metric_names_and_row_fields_are_the_declared_ones() -> None:
    assert metrics.METRICS == tuple(METRIC_NAMES) == tuple(EXPECTED)
    for row_type, columns in (
        (AttemptRow, ATTEMPT_COLUMNS),
        (TimingRow, TIMING_COLUMNS),
        (RunRow, RUN_COLUMNS),
    ):
        assert [field.name for field in dataclasses.fields(row_type)] == columns


def test_every_metric_by_hand() -> None:
    actual = run_metrics(graph_run(), base_run(), timing_rows(), run_row())
    assert_metrics(actual, EXPECTED)
    # The reference used by the export and report tests gives the same numbers.
    assert_metrics(
        reference_metrics(
            as_dicts(graph_run()),
            as_dicts(base_run()),
            as_dicts(timing_rows()),
            dataclasses.asdict(run_row()),
        ),
        EXPECTED,
    )


def test_a_variant_without_memory_has_no_override_or_evidence_metrics() -> None:
    base = base_run()
    actual = run_metrics(base, base, timing_rows("base"), run_row("base"))
    none = {
        "override_rate",
        "correct_override_rate",
        "harmful_override_rate",
        "false_veto_rate",
        "abstention_rate",
        "retrieval_precision",
        "failure_recall",
        "success_recall",
        "evidence_count",
        "evidence_weight",
        "filled_weight",
    }
    assert {name for name, value in actual.items() if value is None} == none
    assert actual["repeated_slips"] == 4  # 4, 5, 9 and 11, not 3


def test_ratios_without_a_denominator_are_none_not_zero() -> None:
    quiet = [attempt(i, S) for i in range(12)]
    actual = run_metrics(quiet, base_run(), timing_rows(), run_row())
    assert (actual["override_rate"], actual["false_veto_rate"]) == (0, 0)  # measured, and zero
    assert (actual["evidence_count"], actual["evidence_weight"]) == (0, 0)
    for name in (
        "correct_override_rate",
        "harmful_override_rate",
        "retrieval_precision",
        "failure_recall",
        "success_recall",
    ):
        assert actual[name] is None, name

    never = run_metrics(graph_run(), base_run((DROP,) * 12), timing_rows(), run_row())
    assert never["false_veto_rate"] is None  # base never succeeded
    # Overrides at 1, 5 and 10 succeed where base failed.
    assert (never["correct_override_rate"], never["harmful_override_rate"]) == (3 / 5, 0)


@pytest.mark.parametrize(
    ("second", "fourth", "recovery", "censored"),
    [
        ((S, SLIP, SLIP), (S, S, S), 0.0, 0),  # a later failure does not matter
        ((SLIP, S, S), (S, S, S), 0.5, 0),
        ((SLIP, DROP, MISS), (SLIP, SLIP, S), 2.5, 1),  # (3 + 2) / 2
        ((SLIP, SLIP, SLIP), (DROP, DROP, DROP), 3.0, 2),
    ],
)
def test_recovery(
    second: tuple[str, ...], fourth: tuple[str, ...], recovery: float, censored: int
) -> None:
    # Failures on matte must not count as a glossy block.
    outcomes = (MISS, MISS, MISS, *second, MISS, MISS, MISS, *fourth)
    table = [attempt(i, outcome) for i, outcome in enumerate(outcomes)]
    actual = run_metrics(table, base_run(), timing_rows(), run_row())
    assert actual["attempts_to_recovery"] == recovery
    assert actual["recovery_censored_blocks"] == censored


def test_a_repeat_needs_a_glossy_slip_with_an_earlier_one() -> None:
    changes: dict[int, tuple[str, int]] = {
        0: (SLIP, 5),  # matte
        3: (SLIP, 0),  # the first
        4: (DROP, 1),  # another failure
        5: (S, 1),
        9: (SLIP, 1),
        10: (SLIP, 7),
    }
    table = [
        attempt(i, changes.get(i, (S, 0))[0], glossy_slip_before=changes.get(i, (S, 0))[1])
        for i in range(12)
    ]
    actual = run_metrics(table, base_run(), timing_rows(), run_row())
    assert (actual["repeated_slips"], actual["repeated_slips_block_4"]) == (2, 2)
    assert actual["glossy_failures"] == 4  # 3, 4, 9, 10


def drop_last(base: list[AttemptRow]) -> list[AttemptRow]:
    return base[:-1]


def other_seed(base: list[AttemptRow]) -> list[AttemptRow]:
    return [dataclasses.replace(row, seed=SEED + 1) for row in base]


def other_condition_key(base: list[AttemptRow]) -> list[AttemptRow]:
    return [*base[:7], dataclasses.replace(base[7], condition_key="f" * 16), *base[8:]]


def other_index(base: list[AttemptRow]) -> list[AttemptRow]:
    return [*base[:11], dataclasses.replace(base[11], index=12)]


def repeated_row(base: list[AttemptRow]) -> list[AttemptRow]:
    return [*base[:11], base[10]]


@pytest.mark.parametrize(
    "break_pairs", [drop_last, other_seed, other_condition_key, other_index, repeated_row]
)
def test_unpaired_rows_are_refused(
    break_pairs: Callable[[list[AttemptRow]], list[AttemptRow]],
) -> None:
    with pytest.raises(ValidationError):
        run_metrics(graph_run(), break_pairs(base_run()), timing_rows(), run_row())


# --- Bootstrap ------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [6001, 7])
def test_interval_equals_an_independent_bootstrap(seed: int) -> None:
    values = [0.0, 3.0, 1.0, 7.5, -2.0, 1.0, 4.25]
    low, high = reference_bootstrap(values, 1000, seed)
    actual = interval(values, resamples=1000, seed=seed)
    assert (actual.n, actual.degenerate) == (7, False)
    assert actual.mean == pytest.approx(14.75 / 7, abs=1e-12)
    assert actual.low == pytest.approx(low, abs=1e-12)
    assert actual.high == pytest.approx(high, abs=1e-12)
    assert low < 14.75 / 7 < high
    assert interval(values, resamples=1000, seed=seed) == actual


def test_interval_drops_none_before_it_draws() -> None:
    values = [None, 0.0, 3.0, None, 1.0]
    kept = interval([0.0, 3.0, 1.0], resamples=400, seed=6001)
    assert interval(values, resamples=400, seed=6001) == kept
    assert kept.n == 3


def test_interval_edge_cases() -> None:
    nothing = Interval(n=0, mean=None, low=None, high=None, degenerate=False)
    assert interval([], resamples=100, seed=1) == nothing
    assert interval([None, None], resamples=100, seed=1) == nothing
    # One seed has a mean but no interval.
    one = Interval(n=1, mean=0.25, low=None, high=None, degenerate=False)
    assert interval([None, 0.25], resamples=100, seed=1) == one
    # Ten times 0.1 sums to 0.9999999999999999, but the limits must be exactly the value.
    same = interval([0.1] * 10, resamples=100, seed=1)
    assert (same.n, same.low, same.high, same.degenerate) == (10, 0.1, 0.1, True)
    assert same.mean == pytest.approx(0.1, abs=1e-15)
    assert interval([0.0, 0.0], resamples=100, seed=1) == Interval(2, 0.0, 0.0, 0.0, True)


def test_paired_interval_resamples_differences_and_drops_incomplete_pairs() -> None:
    first = [5.0, None, 3.0, 9.0, 2.0]
    second = [4.0, 1.0, 3.5, None, 0.0]
    expected = interval([1.0, -0.5, 2.0], resamples=400, seed=6001)
    assert paired_interval(first, second, resamples=400, seed=6001) == expected
    assert expected.n == 3
    # A constant shift has no spread, however much the seeds vary.
    shifted = paired_interval([1.0, 50.0, 7.0], [0.0, 49.0, 6.0], resamples=400, seed=6001)
    assert shifted == Interval(3, 1.0, 1.0, 1.0, True)
    with pytest.raises(ValueError):
        paired_interval([1.0, 2.0], [1.0], resamples=400, seed=6001)


# --- Configuration --------------------------------------------------------------------------------


def test_the_final_config_is_exactly_the_declared_one() -> None:
    path = ROOT / "configs" / "eval_final.toml"
    declared = tomllib.loads(path.read_text())
    grid = [0.25, 0.5, 0.75, 1.0, 1.5]
    # Results of the selection and the build are the only keys that may be added.
    value = declared["bandwidth"].pop("value", None)
    selection = declared["bandwidth"].pop("selection_sha256", None)
    store = declared["frozen_store"].pop("sha256", None)
    assert (value is None) == (selection is None)
    assert value is None or value in grid
    assert all(len(digest) == 64 for digest in (selection, store) if digest is not None)
    assert declared == {
        "schema_version": 1,
        "experiment_id": "m6",
        "regimes": "configs/regimes.toml",
        "preregistration": ".pipeline/preregistration.md",
        "attempts_per_block": 20,
        "seeds": {
            "bandwidth": list(range(1000, 1010)),
            "frozen_store": list(range(1010, 1015)),
            "rehearsal": 1040,
            "final": list(range(3000, 3020)),
        },
        "bandwidth": {"grid": grid, "min_median_support": 4.0},
        "frozen_store": {"path": "artifacts/m6/frozen_store/frozen.sqlite", "records": 320},
        "budget": BUDGET,
        "bootstrap": {"resamples": 10000, "seed": 6001},
        "matte_check": {"max_success_loss": 0.05, "max_extra_steps": 5.0},
        "condition": CONDITIONS,
    }
    settings = load_settings(path)
    assert (settings.bandwidth, settings.selection_sha256) == (value, selection)
    assert (settings.final_seeds, settings.rehearsal_seed) == (tuple(range(3000, 3020)), 1040)
    assert (settings.max_success_loss, settings.max_extra_steps) == (0.05, 5.0)
    assert (settings.bootstrap_resamples, settings.bootstrap_seed) == (10000, 6001)
    # 14 runs of 80 attempts per seed: 17,600 online and 4,800 frozen attempts.
    runs = [track for condition in settings.conditions for track in condition.tracks]
    attempts = {track: 20 * 80 * runs.count(track) for track in ("online", "frozen")}
    assert attempts == {"online": 17_600, "frozen": 4_800}


def test_the_declared_budget_is_the_config_default() -> None:
    defaults = {field.name: field.default for field in dataclasses.fields(MemoryConfig)}
    assert {name: defaults[name] for name in BUDGET} == BUDGET


def test_settings_hold_the_file(tmp_path: Path) -> None:
    path = write_config(tmp_path / "eval.toml", config_content())
    settings = load_settings(path)
    assert settings.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (settings.experiment_id, settings.attempts_per_block) == ("m6-test", 3)
    assert (settings.bandwidth_seeds, settings.frozen_store_seeds) == ((1063,), (1062,))
    assert (settings.bandwidth, settings.selection_sha256) == (None, None)
    assert settings.frozen_store_sha256 is None
    assert settings.bandwidth_grid == (0.25, 0.5, 0.75, 1.0, 1.5)
    by_name = {condition.name: condition for condition in settings.conditions}
    assert list(by_name) == [condition["name"] for condition in CONDITIONS]
    assert by_name["graph"].tracks == ("online", "frozen")
    assert (by_name["graph"].calibrated, by_name["graph"].critic_mode) == (True, "combined")
    assert (by_name["graph"].drop_feature, by_name["graph"].shuffle_outcomes) == (None, False)
    assert by_name["no_finish"].drop_feature == "finish"
    assert by_name["no_recent_history"].drop_feature == "recent_history"
    assert by_name["shuffled_memory"].shuffle_outcomes is True
    assert by_name["no_calibration"].calibrated is False
    assert by_name["critic_return_only"].critic_mode == "return_only"
    assert by_name["critic_risk_only"].critic_mode == "risk_only"

    chosen = {"bandwidth": {"value": 0.75, "selection_sha256": "a" * 64}}
    chosen["frozen_store"] = {"sha256": "b" * 64}
    settings = load_settings(write_config(path, config_content(**chosen)))
    assert (settings.bandwidth, settings.selection_sha256) == (0.75, "a" * 64)
    assert settings.frozen_store_sha256 == "b" * 64


def without(name: str, key: str | None = None) -> dict[str, Any]:
    content = config_content()
    if key is None:
        del content[name]
    else:
        del content[name][key]
    return content


def with_condition(position: int, **changes: Any) -> dict[str, Any]:
    content = config_content()
    content["condition"][position] |= changes
    return content


REQUIRED = [(name, None) for name in config_content()] + [
    (name, key)
    for name, table in config_content().items()
    if isinstance(table, dict)
    for key in table
]


@pytest.mark.parametrize(("name", "key"), REQUIRED)
def test_a_missing_key_is_refused(name: str, key: str | None, tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_settings(write_config(tmp_path / "eval.toml", without(name, key)))


@pytest.mark.parametrize("name", list(BUDGET))
def test_a_budget_other_than_the_default_is_refused(name: str, tmp_path: Path) -> None:
    value = BUDGET[name]
    changed = value + 1 if isinstance(value, int) else value * 1.01
    with pytest.raises(ValidationError):
        load_settings(write_config(tmp_path / "e.toml", config_content(budget={name: changed})))


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(config_content(schema_version=2), id="schema version"),
        pytest.param(config_content(schema_version="1"), id="schema version type"),
        pytest.param(config_content(note="x"), id="unknown key"),
        pytest.param(config_content(seeds={"x": [1]}), id="unknown seed group"),
        pytest.param(config_content(bandwidth={"note": 1}), id="unknown bandwidth key"),
        pytest.param(config_content(budget={"note": 1}), id="unknown budget key"),
        pytest.param(config_content(matte_check={"note": 1}), id="unknown matte key"),
        pytest.param(with_condition(4, note=1), id="unknown condition key"),
        pytest.param(config_content(seeds={"final": []}), id="no final seeds"),
        pytest.param(config_content(seeds={"bandwidth": []}), id="no bandwidth seeds"),
        pytest.param(config_content(seeds={"frozen_store": []}), id="no store seeds"),
        pytest.param(config_content(seeds={"final": [1060, 1060]}), id="repeated seed"),
        pytest.param(config_content(seeds={"final": [1060, 1062]}), id="final in the store"),
        pytest.param(config_content(seeds={"final": [1060, 1063]}), id="final in bandwidth"),
        pytest.param(config_content(seeds={"final": [1060, 1064]}), id="final is rehearsal"),
        pytest.param(config_content(seeds={"bandwidth": [1062]}), id="tuning groups overlap"),
        pytest.param(config_content(seeds={"rehearsal": 1062}), id="rehearsal in the store"),
        pytest.param(with_condition(3, name="graph"), id="repeated condition"),
        pytest.param(
            config_content(bandwidth={"value": 0.6, "selection_sha256": "a" * 64}),
            id="bandwidth outside the grid",
        ),
        pytest.param(config_content(bandwidth={"value": 0.5}), id="value without its hash"),
        pytest.param(
            config_content(bandwidth={"selection_sha256": "a" * 64}), id="hash without its value"
        ),
        pytest.param(with_condition(0, tracks=["online", "frozen"]), id="base in frozen"),
        pytest.param(with_condition(1, tracks=["frozen"]), id="finish rule in frozen"),
        pytest.param(with_condition(0, drop_feature="finish"), id="ablated base"),
        pytest.param(with_condition(0, calibrated=False), id="uncalibrated base"),
        pytest.param(with_condition(1, critic_mode="risk_only"), id="ablated finish rule"),
        pytest.param(with_condition(1, shuffle_outcomes=True), id="shuffled finish rule"),
        pytest.param(with_condition(4, variant="neo4j"), id="unknown variant"),
        pytest.param(with_condition(4, tracks=["offline"]), id="unknown track"),
        pytest.param(with_condition(5, drop_feature="family"), id="unknown feature"),
        pytest.param(with_condition(9, critic_mode="both"), id="unknown critic mode"),
    ],
)
def test_an_invalid_config_is_refused(content: dict[str, Any], tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_settings(write_config(tmp_path / "eval.toml", content))


def test_a_config_that_is_not_toml_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "eval.toml"
    path.write_text("schema_version = [")
    with pytest.raises(ValidationError):
        load_settings(path)


def test_metrics_load_no_simulator() -> None:
    code = (
        "import json, sys\nimport episodic_memory.evaluation.metrics\n"
        "print(json.dumps(sorted(sys.modules)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    loaded = {name.split(".")[0] for name in json.loads(done.stdout)}
    assert "episodic_memory" in loaded
    assert not loaded & {"robosuite", "mujoco"}
