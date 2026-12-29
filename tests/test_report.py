"""Checklist 6.4: every number follows from the exports, and the words follow from the numbers.

The exports are written by hand here, so each result is known in advance: two seeds, 14 runs, 80
attempts each. By default base slips on every glossy cube, and every other condition succeeds
everywhere by overriding to the cautious grasp.
"""

import json
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from eval_helpers import (
    CONFIG,
    EXPORTS,
    FINAL_SEEDS,
    MEMORY,
    METRIC_NAMES,
    RUNS,
    config_content,
    read_csv,
    reference_bootstrap,
    reference_metrics,
    rehash,
    sha256,
    typed,
    write_config,
    write_csv,
)

from episodic_memory import ValidationError
from episodic_memory.evaluation import report
from episodic_memory.evaluation.report import build_summary, render_report
from episodic_memory.evaluation.settings import EvalSettings, load_settings

FINAL = Path("artifacts/m6/final")
RESAMPLES = 500
SLIP, DROP = "slip_during_lift", "drop_after_lift"
Edits = dict[tuple[str, str, int, int], dict[str, Any]]  # track, condition, seed, index
RunName = tuple[str, str]
GRAPH, FLAT, BASE = ("online", "graph"), ("online", "flat"), ("online", "base")


def is_glossy(index: int) -> bool:
    return (index // 20) % 2 == 1


GLOSSY = [i for i in range(80) if is_glossy(i)]
MATTE = [i for i in range(80) if not is_glossy(i)]


def failing(run: RunName, seed: int, indices: list[int], outcome: str = SLIP) -> Edits:
    return {(*run, seed, i): {"outcome": outcome} for i in indices}


def attempt_rows(seed: int, edits: Edits) -> list[dict[str, Any]]:
    table = []
    for track, condition in RUNS:
        memory = condition not in ("base", "finish_rule")
        # 8 slips of each of the three fast families in the calibration that the run can see.
        slips = 0 if condition == "no_calibration" else 24
        for index in range(80):
            glossy = is_glossy(index)
            careful = glossy and condition != "base"
            row: dict[str, Any] = {
                "track": track,
                "condition": condition,
                "variant": condition if condition in ("base", "finish_rule", *MEMORY) else "graph",
                "seed": seed,
                "index": index,
                "block_index": index // 20 + 1,
                "finish": "glossy" if glossy else "matte",
                "condition_key": f"{seed * 100 + index:016x}",
                "candidate_id": "cautious_0" if careful else "standard_0",
                "candidate_family": "cautious" if careful else "standard",
                "selector_source": "base",
                "override": memory and glossy,
                "outcome": SLIP if glossy and condition == "base" else "success",
                "steps": 100 if careful else 60,
                "winner_candidate_id": "cautious_0" if careful and memory else None,
                "fallback_reason": None if memory else "memory_disabled",
                "support": 6.0 if memory else 0.0,
                "margin": 0.5 if careful and memory else 0.0,
                "evidence_n": 150 if memory else 0,
                "relevant_n": 90 if memory else 0,
                "failure_hits": 40 if memory else 0,
                "failure_possible": 50 if memory else 0,
                "success_hits": 45 if memory else 0,
                "success_possible": 48 if memory else 0,
                "evidence_count": 12.5 if memory else 0.0,
                "evidence_weight": 5.5 if memory else 0.0,
                "retrieved_weight": 5.0 if memory else 0.0,
                "filled_weight": 0.5 if memory else 0.0,
                "capped_candidates": 1 if memory else 0,
                "filled_n": 60 if memory else 0,
                "filled_failures": 30 if memory else 0,
                "evidence_key": f"{index:016x}",
                "audit_ok": True,
            }
            row |= edits.get((track, condition, seed, index), {})
            if condition == "finish_rule":
                row["selector_source"] = "rule"
            elif row["override"]:
                row["selector_source"] = "memory"
            row.setdefault("return_value", 0.98 if row["outcome"] == "success" else -0.12)
            row["glossy_slip_before"] = slips
            slips += glossy and row["outcome"] == SLIP
            table.append(row)
    return table


def override_rows(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base = {row["index"]: row["outcome"] for row in attempts if row["condition"] == "base"}
    table = []
    for row in attempts:
        if not row["override"]:
            continue
        before, after = base[row["index"]] == "success", row["outcome"] == "success"
        table.append(
            {name: row[name] for name in ("track", "condition", "seed", "index", "finish")}
            | {
                "decision_id": 65 + row["index"],
                "base_candidate_id": "standard_0",
                "selected_candidate_id": "cautious_0",
                "base_final": 0.8,
                "selected_final": 1.3,
                "margin": 0.5,
                "base_return": 0.0,
                "base_risk": 0.9,
                "base_support": 6.0,
                "selected_return": 0.95,
                "selected_risk": 0.0,
                "selected_support": 6.0,
                "uncertainty": 0.0,
                "base_evidence_ids": "[1, 2]",
                "selected_evidence_ids": "[3, 4]",
                "graph_relations": '{"HAD_OUTCOME": 2}' if row["variant"] == "graph" else "{}",
                "outcome": row["outcome"],
                "base_outcome": base[row["index"]],
                "effect": "neutral" if before == after else "correct" if after else "harmful",
                "explanation": f"cautious_0 beat standard_0 in attempt {row['index']}.",
            }
        )
    return table


STORE_BYTES = 12_345_678


def ran(start: int, finish: int) -> dict[str, str]:
    """Times in minutes after midnight, as seed.json records them."""
    return {
        name: f"2026-01-01T{minute // 60:02}:{minute % 60:02}:00+00:00"
        for name, minute in (("started_at", start), ("finished_at", finish))
    }


def write_seed(directory: Path, seed: int, edits: Edits) -> None:
    rng = np.random.default_rng(seed)
    attempts = attempt_rows(seed, edits)
    calibration = [
        {
            "seed": seed,
            "index": i,
            "finish": "matte" if i % 2 else "glossy",
            "candidate_id": "standard_0",
            "candidate_family": "standard",
            "outcome": "success",
            "return_value": 0.98,
            "steps": 60,
            "condition_key": f"{i:016x}",
        }
        for i in range(64)
    ]
    timings = [
        {name: row[name] for name in ("track", "condition", "seed", "index")}
        | {"latency_ms": float(rng.uniform(1, 9)), "write_ms": float(rng.uniform(1, 9))}
        for row in attempts
    ]
    runs = []
    for track, condition in RUNS:
        decisions = 80 if track == "frozen" or condition == "no_calibration" else 144
        variant = next(row["variant"] for row in attempts if row["condition"] == condition)
        runs.append(
            {
                "track": track,
                "condition": condition,
                "variant": variant,
                "seed": seed,
                "run_id": f"{track}/{condition}/{seed}",
                "config_hash": "0" * 64,
                "decisions": decisions,
                "audits_ok": decisions,
                "issues": 0,
                "database_bytes": int(rng.integers(10**6, 10**7)),
                "trajectory_bytes": 5000,
                "wall_s": 1.5,
                "peak_rss_bytes": 10**8,
            }
        )
    directory.mkdir()
    tables = {
        "attempts.csv": attempts,
        "overrides.csv": override_rows(attempts),
        "calibration.csv": calibration,
        "timings.csv": timings,
        "runs.csv": runs,
    }
    for name, table in tables.items():
        write_csv(directory / name, EXPORTS[name], table)
    record = {
        "schema_version": 1,
        "seed": seed,
        "run_sha256": sha256(directory.parent / "run.json"),
        "files": {name: sha256(directory / name) for name in tables},
        "databases": {},
        "frozen_store_sha256": {"before": "0" * 64, "after": "0" * 64},
        "frozen_store_bytes": STORE_BYTES,
        "command": "runner --final",
        **ran(0, 9),
    }
    (directory / "seed.json").write_text(json.dumps(record, indent=1) + "\n")


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EvalSettings:
    monkeypatch.chdir(tmp_path)
    content = config_content(
        attempts_per_block=20,
        bandwidth={"value": 0.5, "selection_sha256": "a" * 64},
        frozen_store={"sha256": "0" * 64},
        bootstrap={"resamples": RESAMPLES},
    )
    return load_settings(write_config(tmp_path / CONFIG, content).relative_to(tmp_path))


def write_final(
    settings: EvalSettings,
    edits: Edits | None = None,
    records: Mapping[int, Mapping[str, Any]] | None = None,
) -> None:
    """`records` changes the seed.json of a seed. By default one seed runs after the other."""
    FINAL.mkdir(parents=True)
    run = {
        "schema_version": 1,
        "command": "runner --final",
        "mode": "final",
        "commit": "c" * 40,
        "versions": {"mujoco": "3.3.0"},
        "config_sha256": settings.sha256,
        "preregistration_sha256": "1" * 64,
        "regimes_sha256": "2" * 64,
        "frozen_store_sha256": "0" * 64,
        "source_sha256": "3" * 64,
        "started_at": "2026-01-01T00:00:00+00:00",
    }
    (FINAL / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    for position, seed in enumerate(settings.final_seeds):
        directory = FINAL / f"seed-{seed}"
        write_seed(directory, seed, edits or {})
        path = directory / "seed.json"
        changes = ran(10 * position, 10 * position + 9) | dict((records or {}).get(seed, {}))
        path.write_text(json.dumps(json.loads(path.read_text()) | changes, indent=1) + "\n")


def summarize(settings: EvalSettings, edits: Edits | None = None) -> dict[str, Any]:
    write_final(settings, edits)
    return build_summary(FINAL, settings)


def result(summary: Mapping[str, Any], run: RunName, metric: str) -> dict[str, Any]:
    (found,) = [r for r in summary["results"] if (r["track"], r["condition"]) == run]
    return found["metrics"][metric]


def difference(
    summary: Mapping[str, Any], first: RunName, second: RunName, metric: str
) -> dict[str, Any]:
    (found,) = [
        c
        for c in summary["comparisons"]
        if (c["track"], c["condition"], c["minus_track"], c["minus_condition"]) == (*first, *second)
    ]
    return found["metrics"][metric]


def sections(text: str) -> dict[int, str]:
    parts = re.split(r"^## (\d+)\. ", text, flags=re.MULTILINE)
    return {int(number): body for number, body in zip(parts[1::2], parts[2::2], strict=True)}


# --- Numbers --------------------------------------------------------------------------------------


def varied_edits() -> Edits:
    """Different failures in every run and seed, so that no two results agree by accident."""
    rng = np.random.default_rng(5)
    edits: Edits = {}
    for position, run in enumerate(RUNS):
        for seed in FINAL_SEEDS:
            for index in range(80):
                change: dict[str, Any] = {"steps": int(rng.integers(50, 120))}
                if rng.random() < 0.04 * (position + 1):
                    change["outcome"] = (SLIP, DROP)[rng.integers(2)]
                if rng.random() < 0.2 and run[1] not in ("base", "finish_rule"):
                    change |= {"override": False, "fallback_reason": "low_margin"}
                edits[(*run, seed, index)] = change
    return edits


COMPARISONS: list[tuple[RunName, RunName]] = [
    *((run, BASE) for run in RUNS if run[0] == "online" and run != BASE),
    *((("online", v), ("online", "finish_rule")) for v in MEMORY),
    *((run, GRAPH) for run in RUNS[5:11]),
    *((("frozen", v), ("online", name)) for v in MEMORY for name in ("base", "finish_rule")),
    *(
        ((track, a), (track, b))
        for track in ("online", "frozen")
        for a, b in (("graph", "flat"), ("flat", "vector"), ("graph", "vector"))
    ),
]


def assert_interval(actual: Mapping[str, Any], values: list[float | None], where: Any) -> None:
    kept = [value for value in values if value is not None]
    assert actual["n"] == len(kept), where
    if not kept:
        assert (actual["mean"], actual["low"], actual["high"]) == (None, None, None), where
        return
    assert actual["mean"] == pytest.approx(sum(kept) / len(kept), abs=1e-9), where
    if len(kept) == 1:
        assert (actual["low"], actual["high"]) == (None, None), where
        return
    low, high = reference_bootstrap(kept, RESAMPLES, 6001)
    assert actual["low"] == pytest.approx(low, abs=1e-9), where
    assert actual["high"] == pytest.approx(high, abs=1e-9), where


def expected_values() -> dict[RunName, dict[str, list[float | None]]]:
    """Metrics per seed from the CSV files, without the library."""
    values: dict[RunName, dict[str, list[float | None]]] = {
        run: {name: [] for name in METRIC_NAMES} for run in RUNS
    }
    for seed in FINAL_SEEDS:
        tables = {
            name: [typed(row) for row in read_csv(FINAL / f"seed-{seed}" / f"{name}.csv")]
            for name in ("attempts", "timings", "runs")
        }
        base = [row for row in tables["attempts"] if row["condition"] == "base"]
        for run in RUNS:
            attempts, timings, (info,) = (
                [row for row in table if (row["track"], row["condition"]) == run]
                for table in tables.values()
            )
            for name, value in reference_metrics(attempts, base, timings, info).items():
                values[run][name].append(value)
    return values


def test_every_summary_number_follows_from_the_exports(settings: EvalSettings) -> None:
    summary = summarize(settings, varied_edits())
    values = expected_values()
    assert [(r["track"], r["condition"]) for r in summary["results"]] == list(RUNS)
    for run in RUNS:
        for name in METRIC_NAMES:
            assert_interval(result(summary, run, name), values[run][name], (run, name))
    listed = [
        ((c["track"], c["condition"]), (c["minus_track"], c["minus_condition"]))
        for c in summary["comparisons"]
    ]
    assert sorted(listed) == sorted(COMPARISONS)
    for first, second in COMPARISONS:
        for name in METRIC_NAMES:
            paired = [
                None if a is None or b is None else a - b
                for a, b in zip(values[first][name], values[second][name], strict=True)
            ]
            entry = difference(summary, first, second, name)
            assert_interval(entry, paired, (first, second, name))


def shown(cell: str) -> list[float]:
    return [float(number.replace(",", "")) for number in re.findall(r"-?\d[\d,]*\.?\d*", cell)]


def tables(text: str) -> Iterator[tuple[list[str], list[list[str]]]]:
    """Header and body cells of every Markdown table."""
    for block in re.findall(r"(?:^\|.*\n)+", text, flags=re.MULTILINE):
        cells = [[c.strip() for c in line.strip("|").split("|")] for line in block.splitlines()]
        yield cells[0], cells[2:]


def test_the_report_and_the_csv_show_the_same_numbers(settings: EvalSettings) -> None:
    summary = summarize(settings, varied_edits())
    values = expected_values()
    parts = sections(render_report(summary))
    checked = 0
    for number, runs in ((2, RUNS[:5]), (3, RUNS[11:])):
        header, body = next(tables(parts[number]))
        assert header[1:] == ["/".join(run) for run in runs]
        assert [row[0] for row in body] == METRIC_NAMES
        for name, *cells in body:
            for run, cell in zip(runs, cells, strict=True):
                kept = [value for value in values[run][name] if value is not None]
                if not kept:
                    assert not shown(cell), (run, name)
                    continue
                expected = [sum(kept) / 2, *reference_bootstrap(kept, RESAMPLES, 6001), 2]
                for number_shown, value in zip(shown(cell), expected, strict=True):
                    # Three decimals, or whole numbers from 1000.
                    error = 0.5 if abs(value) >= 999 else 0.0005
                    assert number_shown == pytest.approx(value, abs=error * 1.01), (run, name)
                    assert (number_shown == 0) == (value == 0), (run, name)
                    checked += 1
    assert checked > 700

    report.main([])
    table = read_csv(Path("artifacts/m6/summary.csv"))
    assert len(table) == (len(RUNS) + len(COMPARISONS)) * len(METRIC_NAMES)
    for row in table:
        run = (row["track"], row["condition"])
        if row["minus_condition"]:
            other = (row["minus_track"], row["minus_condition"])
            entry = difference(summary, run, other, row["metric"])
        else:
            entry = result(summary, run, row["metric"])
        for name in ("mean", "low", "high"):
            assert row[name] == ("" if entry[name] is None else repr(entry[name]))
        assert int(row["n"]) == entry["n"]


# --- The primary claim ----------------------------------------------------------------------------


def both(run: RunName, indices: list[int], outcome: str = SLIP) -> Edits:
    return {k: v for seed in FINAL_SEEDS for k, v in failing(run, seed, indices, outcome).items()}


def slower(extra: int, count: int) -> Edits:
    """Graph takes `extra` more steps in `count` of its 40 matte attempts, in both seeds."""
    return {(*GRAPH, seed, i): {"steps": 60 + extra} for seed in FINAL_SEEDS for i in MATTE[:count]}


@pytest.mark.parametrize(
    ("edits", "supported"),
    [
        pytest.param({}, True, id="all three hold"),
        # Exactly the margins pass. 38/40 - 40/40 is just below -0.05 in floating point.
        pytest.param(both(GRAPH, MATTE[:2], DROP), True, id="2 of 40 matte lost"),
        pytest.param(both(GRAPH, MATTE[:3], DROP), False, id="3 of 40 matte lost"),
        # The mean loss is 0.05, but the interval reaches 0.1.
        pytest.param(failing(GRAPH, 1060, MATTE[:4], DROP), False, id="matte lost in one seed"),
        pytest.param(slower(5, 40), True, id="5 steps slower"),
        pytest.param(slower(6, 40), False, id="6 steps slower"),
        pytest.param(slower(40, 40), False, id="always cautious"),
        # As many repeated slips as base in one seed: the upper limit is 0, which is not below 0.
        pytest.param(failing(GRAPH, 1060, GLOSSY), False, id="slips reduced in one seed only"),
        pytest.param(both(GRAPH, GLOSSY), False, id="no reduction"),
    ],
)
def test_the_primary_claim_needs_all_three_conditions(
    edits: Edits, supported: bool, settings: EvalSettings
) -> None:
    text = sections(render_report(summarize(settings, edits)))[1].lower()
    assert ("not supported" in text) is not supported
    assert "supported" in text
    for metric in ("repeated_slips", "success_matte", "steps_matte"):
        assert metric in text


def test_an_interval_without_spread_is_marked(settings: EvalSettings) -> None:
    summary = summarize(settings)
    entry = difference(summary, GRAPH, BASE, "repeated_slips")
    # Base repeats all 40 glossy slips, because calibration already held slips. Graph has none.
    assert (entry["mean"], entry["low"], entry["high"]) == (-40, -40, -40)
    assert entry["degenerate"] is True
    text = render_report(summary)
    assert "variation between seeds" in text and "certainty" in text
    assert "-40.000 [-40.000, -40.000]*" in sections(text)[1]


INTERVAL = re.compile(r"\[(-?[\d,.]+), (-?[\d,.]+)\](\*?)")


def test_every_printed_interval_without_spread_carries_the_mark(settings: EvalSettings) -> None:
    # Graph slips 9 times more than flat in both seeds. Online vector slips 1 and 4 times more.
    vector = ("online", "vector")
    edits = both(GRAPH, GLOSSY[:9]) | both(vector, GLOSSY[:1]) | failing(vector, 1061, GLOSSY[:4])
    text = render_report(summarize(settings, edits))
    parts = sections(text)
    for number in (1, 2, 3, 4, 5, 6, 7, 9, 10):
        found = INTERVAL.findall(parts[number])
        assert found, number
        for low, high, mark in found:
            assert (mark == "*") == (low == high), (number, low, high)
    # Not only in the tables of results: the differences and the verdict lines have them too.
    assert "higher by 9.000, interval [9.000, 9.000]*" in parts[5]
    assert "lower by 40.000, interval [-40.000, -40.000]*" in parts[2]
    assert re.search(r"\[1\.000, 4\.000\](?!\*)", parts[2])
    # The mark is explained before it is first used.
    legend = text.split("## 1. ")[0].lower()
    assert "asterisk" in legend and "variation between seeds" in legend and "certainty" in legend


# --- Wording --------------------------------------------------------------------------------------


def test_the_three_wordings_of_a_difference(settings: EvalSettings) -> None:
    edits = failing(GRAPH, 1060, GLOSSY[:3]) | failing(FLAT, 1061, GLOSSY[:3])
    edits |= both(("frozen", "graph"), GLOSSY[:2]) | failing(("frozen", "graph"), 1061, GLOSSY[:4])
    summary = summarize(settings, edits)
    # Online the seeds disagree, +3 and -3. In the frozen track graph slips 2 and 4 times more.
    undecided = difference(summary, GRAPH, FLAT, "repeated_slips")
    assert (undecided["low"], undecided["mean"], undecided["high"]) == (-3, 0, 3)
    assert undecided["wording"] == "no difference detected"
    worse = difference(summary, ("frozen", "graph"), ("frozen", "flat"), "repeated_slips")
    assert (worse["low"], worse["mean"], worse["high"]) == (2, 3, 4)
    assert "higher" in worse["wording"]
    assert shown(worse["wording"]) == [3, 2, 4]
    same = difference(summary, GRAPH, FLAT, "steps_matte")
    assert same["wording"] == "identical in all 2 seeds"
    text = render_report(summary)
    for wording in (undecided["wording"], worse["wording"], same["wording"]):
        assert wording in sections(text)[5]
    assert not re.search(r"\bequal\b", text)


def test_an_interval_that_touches_zero_is_no_difference(settings: EvalSettings) -> None:
    summary = summarize(settings, failing(GRAPH, 1060, GLOSSY[:3]))
    entry = difference(summary, GRAPH, FLAT, "repeated_slips")
    assert (entry["low"], entry["high"]) == (0, 3)
    assert entry["wording"] == "no difference detected"


CLAIMS_A_WIN = re.compile(r"graph (?:beat|wins|won|is better|outperform)", re.IGNORECASE)


@pytest.mark.parametrize(
    ("edits", "expected"),
    [
        pytest.param({}, "identical", id="identical"),
        pytest.param(failing(FLAT, 1060, GLOSSY[:9]), "difference", id="undetected"),
        pytest.param(both(GRAPH, GLOSSY[:9]), "graph lost", id="graph loses"),
        pytest.param(both(FLAT, GLOSSY[:9]), "graph beat", id="graph wins"),
    ],
)
def test_graph_against_flat_is_said_plainly(
    edits: Edits, expected: str, settings: EvalSettings
) -> None:
    text = sections(render_report(summarize(settings, edits)))[5]
    (online,) = [line for line in text.splitlines() if line.lower().startswith("**online")]
    (frozen,) = [line for line in text.splitlines() if line.lower().startswith("**frozen")]
    assert expected in online.lower()
    if expected == "graph beat":
        assert "did not" not in online
    else:
        assert not CLAIMS_A_WIN.search(online.replace("did not beat", ""))
    assert "did not beat" in frozen and "identical" in frozen  # judged on its own


def test_the_evidence_of_graph_and_flat_is_compared(settings: EvalSettings) -> None:
    edits: Edits = {(*GRAPH, s, i): {"evidence_key": "f" * 16} for s in (1060,) for i in range(40)}
    for seed in FINAL_SEEDS:
        for i in range(80):
            changed = {"filled_failures": 45, "filled_weight": 0.75, "evidence_weight": 5.75}
            key = (*GRAPH, seed, i)
            edits[key] = edits.get(key, {}) | changed
    evidence = summarize(settings, edits)["evidence"]
    used = {(row["track"], row["condition"]): row for row in evidence["used"]}
    assert used[GRAPH]["filled_failure_share"] == pytest.approx(45 / 60)
    assert used[FLAT]["filled_failure_share"] == pytest.approx(30 / 60)
    assert used[GRAPH]["filled_weight"] == pytest.approx(0.75)
    assert used[FLAT]["total_weight"] == pytest.approx(5.5)
    same = {(row["track"], row["first"], row["second"]): row for row in evidence["same_evidence"]}
    assert same["online", "graph", "flat"]["share"] == pytest.approx(120 / 160)
    assert same["frozen", "graph", "flat"]["share"] == 1
    # Two paths in each of graph's 40 overrides, in two seeds.
    assert evidence["graph_override_paths"]["online"] == {"HAD_OUTCOME": 160}


# --- Structure ------------------------------------------------------------------------------------


def test_sections_and_hypotheses_are_complete(settings: EvalSettings) -> None:
    assert "interrupted-1" not in render_report(summarize(settings))
    (FINAL / "seed-1060.interrupted-1").mkdir()
    parts = sections(render_report(build_summary(FINAL, settings)))
    assert list(parts) == list(range(1, 12))
    assert "seed-1060.interrupted-1" in parts[11]
    for number, title in {
        1: "primary",
        2: "online",
        3: "frozen",
        5: "graph against flat",
        7: "ablations",
        8: "overrides",
        10: "hypotheses",
    }.items():
        assert title in parts[number].splitlines()[0].lower()
    assert re.findall(r"\bH\d\b", parts[10]) == [f"H{i}" for i in range(1, 10)]
    for name in (name for track, name in RUNS[5:11]):
        assert f"online/{name}" in parts[7]
    assert settings.sha256 in parts[11]


# --- Hypotheses -----------------------------------------------------------------------------------

YES, NO, UNDEFINED = "supported", "not supported", "undefined"
SAME, DIFFERENT = "not contradicted", "contradicted"  # H4, H5, H6 and H9 predict no difference
PREDICTS_NO_DIFFERENCE = ("H4", "H5", "H6", "H9")
RULE: RunName = ("online", "finish_rule")
MEMORY_RUNS: list[RunName] = [(track, v) for track in ("online", "frozen") for v in MEMORY]
NO_FINISH, NO_CALIBRATION, SHUFFLED = (
    ("online", name) for name in ("no_finish", "no_calibration", "shuffled_memory")
)
MINOR: list[RunName] = [
    ("online", name) for name in ("no_recent_history", "critic_return_only", "critic_risk_only")
]


def verdicts(text: str) -> dict[str, str]:
    """The verdict of each hypothesis, after checking that it may use that word at all."""
    part = sections(text)[10]
    found = dict(re.findall(r"^\*\*(H\d): ([a-z ]+)\.\*\*", part, flags=re.MULTILINE))
    assert list(found) == [f"H{i}" for i in range(1, 10)]
    for name, verdict in found.items():
        predicts_none = name in PREDICTS_NO_DIFFERENCE
        assert verdict in ((SAME, DIFFERENT) if predicts_none else (YES, NO)) + (UNDEFINED,), name
        if predicts_none:
            body = part.split(f"**{name}: ")[1].split("**H")[0]
            assert "supported" not in body.lower(), name
    return found


def merged(*parts: Edits) -> Edits:
    return {key: value for part in parts for key, value in part.items()}


def every(runs: list[RunName], indices: list[int], outcome: str = SLIP) -> Edits:
    return merged(*(both(run, indices, outcome) for run in runs))


def one_seed(run: RunName, indices: list[int], outcome: str = SLIP) -> Edits:
    return failing(run, 1060, indices, outcome)


def with_steps(run: RunName, extra: list[int]) -> Edits:
    """The extra steps of the first matte attempts, in both seeds."""
    return {
        (*run, seed, i): {"steps": 60 + more}
        for seed in FINAL_SEEDS
        for i, more in zip(MATTE, extra, strict=False)
    }


def with_return(run: RunName, seeds: tuple[int, ...]) -> Edits:
    """Base's outcomes with one other return."""
    edits = both(run, GLOSSY)
    for seed in seeds:
        edits[(*run, seed, 0)] = {"return_value": 0.97}
    return edits


# With two seeds, the limits are the two seeds' values. Base slips 40 times, and all others never,
# unless edited. FEWEST is one repeated slip less than base in both seeds, so the limits are -1, -1.
FEWEST = every(MEMORY_RUNS, GLOSSY[:39])
LAST = GLOSSY[39:]
ALL_BUT = {run: [other for other in MEMORY_RUNS if other != run] for run in MEMORY_RUNS}

SCENARIOS: dict[str, tuple[Edits, dict[str, str]]] = {
    "one slip less than base": (
        FEWEST,
        # Shuffled memory never slips: (0 - 39) / (40 - 39) is far below 0.5.
        {"H1": YES, "H2": YES, "H4": SAME, "H5": SAME, "H8": NO},
    ),
    "graph ties base in one seed": (  # limits -1 and 0
        merged(FEWEST, one_seed(GRAPH, GLOSSY)),
        {"H1": NO, "H2": YES},
    ),
    **{
        f"{'/'.join(run)} ties base in one seed": (
            merged(FEWEST, one_seed(run, GLOSSY)),
            {"H1": YES, "H2": NO},
        )
        for run in MEMORY_RUNS
        if run != GRAPH
    },
    # H3 is about graph, H7 about no_finish. H6 compares no_calibration with base, H8 is a share.
    "matte loss of 2 in 40": (
        merged(
            both(GRAPH, MATTE[:2], DROP),
            both(NO_FINISH, MATTE[:2], DROP),
            both(NO_CALIBRATION, GLOSSY),  # exactly base
            both(SHUFFLED, GLOSSY[:20]),  # 20 / 40 is not above 0.5
        ),
        {"H3": YES, "H6": SAME, "H7": NO, "H8": NO},
    ),
    "matte loss of 3 in 40": (
        merged(
            both(GRAPH, MATTE[:3], DROP),
            both(NO_FINISH, MATTE[:3], DROP),
            both(NO_CALIBRATION, GLOSSY[:39]),
            one_seed(NO_CALIBRATION, GLOSSY),  # better by one in one seed: 0 is a limit
            both(SHUFFLED, GLOSSY[:21]),  # 21 / 40
        ),
        {"H3": NO, "H6": SAME, "H7": YES, "H8": YES},
    ),
    "5 more steps": (
        merged(
            with_steps(GRAPH, [5] * 40),
            with_steps(NO_FINISH, [5] * 40),
            both(NO_CALIBRATION, GLOSSY[:39]),  # better by one in both seeds
            both(SHUFFLED, GLOSSY[:21]),
            one_seed(SHUFFLED, GLOSSY[21:22]),  # 22 and 21
        ),
        {"H3": YES, "H6": DIFFERENT, "H7": NO, "H8": YES},
    ),
    "5.025 more steps": (
        merged(
            with_steps(GRAPH, [6] + [5] * 39),
            with_steps(NO_FINISH, [6] + [5] * 39),
            with_return(NO_CALIBRATION, FINAL_SEEDS),  # equal success, lower return in both seeds
        ),
        {"H3": NO, "H6": DIFFERENT, "H7": YES, "H8": NO},
    ),
    # The share is taken of graph's reduction, not of base's slips: 25 / 40 would be above 0.5.
    "shuffling loses half of a smaller reduction": (
        merged(
            both(GRAPH, GLOSSY[:10]),
            both(SHUFFLED, GLOSSY[:25]),  # (25 - 10) / (40 - 10)
            with_return(NO_CALIBRATION, (1060,)),  # 0 is a limit
        ),
        {"H1": YES, "H6": SAME, "H8": NO},
    ),
    "shuffling loses more than half of a smaller reduction": (
        merged(both(GRAPH, GLOSSY[:10]), both(SHUFFLED, GLOSSY[:26])),
        {"H8": YES},
    ),
    "graph has no reduction to lose": (
        both(GRAPH, GLOSSY),
        {"H1": NO, "H2": YES, "H8": UNDEFINED},
    ),
    "graph slips more than base": (
        merged(
            both(GRAPH, GLOSSY),
            {(*BASE, seed, LAST[0]): {"outcome": "success"} for seed in FINAL_SEEDS},
        ),
        {"H1": NO, "H8": UNDEFINED},
    ),
    # H4: a win needs limits on the good side of 0, in success or in slips, for any variant.
    "every variant beats the rule": (
        merged(both(RULE, MATTE[:1], DROP), both(MINOR[0], MATTE[:1], DROP)),
        {"H4": DIFFERENT, "H5": SAME, "H9": DIFFERENT},
    ),
    "every variant beats the rule in one seed": (
        merged(one_seed(RULE, MATTE[:1], DROP), *(one_seed(r, MATTE[:1], DROP) for r in MINOR)),
        {"H4": SAME, "H5": SAME, "H9": SAME},
    ),
    "the rule slips where memory drops": (  # equal success, fewer slips
        merged(both(RULE, LAST), every(MEMORY_RUNS, LAST, DROP)),
        {"H4": DIFFERENT, "H5": SAME},
    ),
    "the rule slips where memory drops in one seed": (
        merged(one_seed(RULE, LAST), *(one_seed(run, LAST, DROP) for run in MEMORY_RUNS)),
        {"H4": SAME, "H5": SAME},
    ),
    **{
        f"only {'/'.join(run)} beats the rule": (
            merged(both(RULE, MATTE[:1], DROP), every(ALL_BUT[run], MATTE[:1], DROP)),
            {"H4": DIFFERENT, "H5": DIFFERENT},
        )
        for run in MEMORY_RUNS
    },
    "memory loses to the rule": (every(MEMORY_RUNS, LAST), {"H4": SAME, "H5": SAME}),
    "frozen flat slips where the others drop": (
        merged(
            both(("frozen", "flat"), LAST),
            every([("frozen", "graph"), ("frozen", "vector")], LAST, DROP),
            both(MINOR[1], MATTE[:1], DROP),
        ),
        {"H5": DIFFERENT, "H9": DIFFERENT},
    ),
    # Graph and flat touch 0, flat and vector touch 0, but graph and vector do not.
    **{
        f"only graph and vector differ, {track}": (
            merged(
                both((track, "vector"), MATTE[:1], DROP),
                one_seed((track, "flat"), MATTE[:1], DROP),
                both(MINOR[2], MATTE[:1], DROP) if track == "frozen" else {},
            ),
            {"H5": DIFFERENT, "H9": DIFFERENT if track == "frozen" else SAME},
        )
        for track in ("online", "frozen")
    },
    "flat differs in one seed": (one_seed(FLAT, MATTE[:1], DROP), {"H5": SAME}),
    "a critic slips where graph drops": (
        merged(both(MINOR[1], LAST), every([GRAPH, MINOR[0], MINOR[2]], LAST, DROP)),
        {"H9": DIFFERENT},
    ),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_hypothesis_verdicts(name: str, settings: EvalSettings) -> None:
    edits, expected = SCENARIOS[name]
    actual = verdicts(render_report(summarize(settings, edits)))
    assert {hypothesis: actual[hypothesis] for hypothesis in expected} == expected


def test_the_scenarios_reach_both_sides_of_every_rule() -> None:
    reached = {pair for _, expected in SCENARIOS.values() for pair in expected.items()}
    for i in range(1, 10):
        sides = (SAME, DIFFERENT) if f"H{i}" in PREDICTS_NO_DIFFERENCE else (YES, NO)
        assert {(f"H{i}", side) for side in sides} <= reached


def test_one_seed_has_no_limits_so_the_rules_about_limits_are_undefined(
    settings: EvalSettings,
) -> None:
    content = config_content(seeds={"final": [1060]}, bootstrap={"resamples": RESAMPLES})
    single = load_settings(write_config(CONFIG, content))
    edits = both(SHUFFLED, GLOSSY[:21])
    expected = {f"H{i}": UNDEFINED for i in range(1, 10)}
    # H8 is about means, which one seed has: 21 / 40.
    assert verdicts(render_report(summarize(single, edits))) == expected | {"H8": YES}


# --- Partial seeds, small numbers, and what the seeds record --------------------------------------

EXTRA = 1065  # a label only: its exports are written by hand like the others


@pytest.fixture
def three(settings: EvalSettings) -> EvalSettings:
    content = config_content(
        attempts_per_block=20, seeds={"final": [*FINAL_SEEDS, EXTRA]}, bootstrap={"resamples": 500}
    )
    return load_settings(write_config(CONFIG, content))


def without_overrides(run: RunName, seed: int) -> Edits:
    return {(*run, seed, i): {"override": False} for i in range(80)}


def test_means_and_differences_over_fewer_seeds_say_so(three: EvalSettings) -> None:
    # Graph overrides in two of three seeds, always correctly, like flat in all three: so the
    # differences are 0 and 0. Vector overrides in one seed, once in vain: 39 / 40 - 1.
    vector = ("online", "vector")
    edits = merged(
        without_overrides(GRAPH, EXTRA),
        without_overrides(vector, EXTRA),
        without_overrides(vector, 1061),
        {(*vector, 1060, GLOSSY[0]): {"outcome": SLIP}},
    )
    summary = summarize(three, edits)
    name = "correct_override_rate"
    assert (result(summary, GRAPH, name)["n"], result(summary, vector, name)["n"]) == (2, 1)
    same = difference(summary, GRAPH, FLAT, name)["wording"]
    assert "identical in all" not in same and "2 of 3 seeds" in same
    lower = difference(summary, FLAT, vector, name)["wording"]
    assert "higher by 0.025" in lower and "1 of 3 seeds" in lower
    assert difference(summary, GRAPH, FLAT, "steps_matte")["wording"] == "identical in all 3 seeds"

    text = render_report(summary)
    parts = sections(text)
    assert same in parts[5] and lower in parts[6]
    partial = 0
    for number in (2, 3, 7):
        header, body = next(tables(parts[number]))
        for metric, *cells in body:
            for run, cell in zip(header[1:], cells, strict=True):
                track, condition = run.split("/")
                n = result(summary, (track, condition), metric)["n"]
                assert (f"{n} of 3 seeds" in cell) == (0 < n < 3), (run, metric, cell)
                partial += 0 < n < 3
    assert partial >= 4
    for entry in summary["comparisons"]:
        for metric, found in entry["metrics"].items():
            n, wording = found["n"], found["wording"]
            assert (f"{n} of 3 seeds" in wording) == (0 < n < 3), (metric, wording)
            assert ("identical in all" in wording) <= (n == 3), (metric, wording)


def test_small_values_are_not_printed_as_zero(settings: EvalSettings) -> None:
    edits: Edits = {}
    for seed in FINAL_SEEDS:
        for i in range(80):
            edits[(*GRAPH, seed, i)] = {
                "filled_weight": 0.00037,
                "filled_failures": int(i == 0),  # 1 of 80 x 60 = 0.000208
                "return_value": 0.9796,  # 0.98 for flat, so 0.0004 less
            }
            edits[(*FLAT, seed, i)] = {"filled_weight": 0.0, "filled_failures": 0}
    parts = sections(render_report(summarize(settings, edits)))
    header, body = next(tables(parts[2]))
    cells = {row[0]: dict(zip(header[1:], row[1:], strict=True)) for row in body}
    assert "0.00037 [0.00037, 0.00037]*" in cells["filled_weight"]["online/graph"]
    assert "0.000 [0.000, 0.000]*" in cells["filled_weight"]["online/flat"]  # exactly 0
    assert "higher by 0.00037, interval [0.00037, 0.00037]*" in parts[5]
    assert "lower by 0.00040, interval [-0.00040, -0.00040]*" in parts[5]
    (graph,) = [line for line in parts[5].splitlines() if line.startswith("| online/graph |")]
    assert "0.00021" in graph and "0.00037" in graph


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        pytest.param([(0, 9), (10, 19), (20, 29)], set(), id="one after the other"),
        pytest.param([(20, 29), (10, 19), (0, 9)], set(), id="in another order"),
        pytest.param([(0, 11), (10, 19), (20, 29)], {1060, 1061}, id="neighbours"),
        # The first and the last overlap, but neither overlaps the seed in the middle of the list.
        pytest.param([(0, 25), (30, 39), (20, 29)], {1060, EXTRA}, id="first and last"),
        pytest.param([(0, 60), (10, 19), (30, 39)], {1060, 1061, EXTRA}, id="within a long one"),
    ],
)
def test_overlapping_seeds_are_listed(
    times: list[tuple[int, int]], expected: set[int], three: EvalSettings
) -> None:
    seeds = (*FINAL_SEEDS, EXTRA)
    records = {seed: ran(*pair) for seed, pair in zip(seeds, times, strict=True)}
    write_final(three, records=records)
    text = render_report(build_summary(FINAL, three))
    lines = [line for line in text.splitlines() if re.search("overlap|same time", line)]
    assert {int(seed) for line in lines for seed in re.findall(r"\b10\d\d\b", line)} == expected
    if not expected:
        assert any(re.search(r"\b(no|none)\b", line, re.IGNORECASE) for line in lines)


def test_the_size_of_the_shared_store_is_given(settings: EvalSettings) -> None:
    text = sections(render_report(summarize(settings)))[9]
    (line,) = [line for line in text.splitlines() if "shared store" in line]
    assert "storage_bytes" in line and "frozen" in line
    assert STORE_BYTES in shown(line)


def test_different_store_sizes_are_reported_not_refused(three: EvalSettings) -> None:
    same = sections(render_report(summarize(three)))[9]
    (line,) = [line for line in same.splitlines() if "shared store" in line]
    assert "differ" not in line
    # The smallest is in the middle and the largest is first, so no position gives them.
    sizes = {1060: 12_351_826, 1061: 12_345_678, EXTRA: 12_350_000}
    for seed, size in sizes.items():
        path = FINAL / f"seed-{seed}" / "seed.json"
        content = json.loads(path.read_text()) | {"frozen_store_bytes": size}
        path.write_text(json.dumps(content, indent=1) + "\n")
    text = sections(render_report(build_summary(FINAL, three)))[9]
    (line,) = [line for line in text.splitlines() if "shared store" in line]
    assert "differ" in line
    assert {12_345_678, 12_351_826} <= set(shown(line))
    assert 12_350_000 not in shown(line)
    assert report.main([]) == 0
    assert report.main(["--check"]) == 0


@pytest.mark.parametrize("overlapping", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
def test_the_overlap_sentence_covers_finished_seeds_only(
    interrupted: bool, overlapping: bool, settings: EvalSettings
) -> None:
    write_final(settings, records={1061: ran(5, 14)} if overlapping else None)
    if interrupted:
        (FINAL / "seed-1060.interrupted-1").mkdir()
    text = render_report(build_summary(FINAL, settings))
    assert ("No finished seeds ran at the same time" in text) is not overlapping
    assert "No seeds ran at the same time" not in text
    unknown = re.search(r"[^.]*overlap with interrupted attempts is not known", text, re.IGNORECASE)
    assert bool(unknown) is interrupted


@pytest.mark.parametrize(
    ("times", "overlapping"),
    [
        pytest.param([(0, 9), (19, 10), (20, 29)], set(), id="others apart"),
        pytest.param([(0, 25), (19, 10), (20, 29)], {1060, EXTRA}, id="others overlap"),
    ],
)
def test_a_clock_that_was_set_back_leaves_the_overlap_unknown(
    times: list[tuple[int, int]], overlapping: set[int], three: EvalSettings
) -> None:
    records = {s: ran(*pair) for s, pair in zip((*FINAL_SEEDS, EXTRA), times, strict=True)}
    write_final(three, records=records)
    text = render_report(build_summary(FINAL, three))
    assert not re.search(r"no (finished )?seeds (ran at the same time|overlap)", text, re.I)
    sentences = [s for s in re.split(r"(?<=\.)\s", text) if re.search("overlap|unusable", s)]
    unusable = " ".join(s for s in sentences if "unusable" in s)
    assert set(re.findall(r"\b10\d\d\b", unusable)) == {"1061"}
    assert any("overlap" in s and "not known" in s for s in sentences)
    listed = " ".join(s for s in sentences if "overlapped in time" in s)
    assert {int(seed) for seed in re.findall(r"\b10\d\d\b", listed)} == overlapping
    assert report.main([]) == 0
    assert report.main(["--check"]) == 0


@pytest.mark.parametrize("name", ["started_at", "finished_at"])
@pytest.mark.parametrize("value", [None, "", "yesterday", 5])
def test_an_unreadable_time_is_still_refused(name: str, value: Any, settings: EvalSettings) -> None:
    write_final(settings, records={1061: {name: value}})
    with pytest.raises(ValidationError):
        build_summary(FINAL, settings)


def test_a_missing_time_is_still_refused(settings: EvalSettings) -> None:
    write_final(settings)
    path = FINAL / "seed-1061" / "seed.json"
    good = json.loads(path.read_text())
    for name in ("started_at", "finished_at"):
        path.write_text(json.dumps({k: v for k, v in good.items() if k != name}))
        with pytest.raises(ValidationError):
            build_summary(FINAL, settings)


def test_the_commands_say_which_batches_are_missing(settings: EvalSettings) -> None:
    text = sections(render_report(summarize(settings)))[11]
    commands = text.split("**Commands**")[1].split("**Hashes")[0]
    sentence = " ".join(commands.split())
    assert re.search(
        r"batch that finished no seed is not shown,? unless it was the first", sentence
    )


def test_the_limits_refer_to_h4_and_every_batch_is_named(settings: EvalSettings) -> None:
    # Memory beats the rule here, so a fixed sentence about it would be wrong.
    edits = both(RULE, MATTE[:1], DROP)
    commands = ["runner --final --seeds 1060-1060", "runner --final --seeds 1061-1061"]
    records = {s: {"command": c} for s, c in zip(FINAL_SEEDS, commands, strict=True)}
    write_final(settings, edits, records)
    text = render_report(build_summary(FINAL, settings))
    assert verdicts(text)["H4"] == DIFFERENT
    limits = sections(text)[11]
    assert "H4" in limits
    assert not re.search(r"not beat|cannot beat", limits)
    assert all(command in limits for command in commands) or "several batches" in limits


# --- Overrides ------------------------------------------------------------------------------------


def test_every_override_is_counted_and_every_harmful_one_listed(settings: EvalSettings) -> None:
    edits = failing(GRAPH, 1060, GLOSSY[:2]) | {
        # Base succeeds where graph fails: harmful. Where both succeed: neutral.
        (*BASE, 1060, GLOSSY[0]): {"outcome": "success"},
        (*BASE, 1061, GLOSSY[7]): {"outcome": "success"},
        (*GRAPH, 1061, GLOSSY[8]): {"override": False, "candidate_id": "standard_0"},
    }
    summary = summarize(settings, edits)
    counts = {(row["track"], row["condition"]): row for row in summary["overrides"]["counts"]}
    # Graph made 80 - 1 overrides. Two failed, one of them harmful. One succeeded like base.
    assert {k: counts[GRAPH][k] for k in ("overrides", "correct", "neutral", "harmful")} == {
        "overrides": 79,
        "correct": 76,
        "neutral": 2,
        "harmful": 1,
    }
    assert counts[BASE]["overrides"] == counts["online", "finish_rule"]["overrides"] == 0
    # 12 memory runs of 80 overrides each, less one.
    text = sections(render_report(summary))[8]
    assert "959" in text
    assert "Worked example" in text
    harmful = text.split("Harmful overrides")[-1]
    assert harmful.count("cautious_0 beat standard_0") == 1
    assert re.search(rf"seed 1060, attempt {GLOSSY[0]}\b", harmful)


def drop_one_override(table: list[dict[str, str]]) -> list[dict[str, str]]:
    return table[1:]


def repeat_one_override(table: list[dict[str, str]]) -> list[dict[str, str]]:
    return [*table, table[-1]]


def replace_one_override(table: list[dict[str, str]]) -> list[dict[str, str]]:
    """The count is right, but one override is missing and another is listed twice."""
    return [table[1], *table[1:]]


@pytest.mark.parametrize("change", [drop_one_override, repeat_one_override, replace_one_override])
def test_an_unexplained_override_stops_the_report(
    change: Callable[[list[dict[str, str]]], list[dict[str, str]]], settings: EvalSettings
) -> None:
    write_final(settings)
    path = FINAL / "seed-1060" / "overrides.csv"
    write_csv(path, EXPORTS[path.name], change(read_csv(path)))
    rehash(path.parent, path.name)
    with pytest.raises(ValidationError):
        build_summary(FINAL, settings)


# --- Integrity ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(EXPORTS))
def test_a_changed_export_stops_the_report(name: str, settings: EvalSettings) -> None:
    write_final(settings)
    path = FINAL / "seed-1061" / name
    content = path.read_bytes()
    path.write_bytes(content[:-2] + bytes([content[-2] ^ 1]) + content[-1:])
    with pytest.raises(ValidationError):
        build_summary(FINAL, settings)


def test_missing_seeds_and_other_configs_stop_the_report(settings: EvalSettings) -> None:
    write_final(settings)
    seed = FINAL / "seed-1061"
    seed.rename("elsewhere")
    with pytest.raises((ValidationError, OSError)):
        build_summary(FINAL, settings)
    Path("elsewhere").rename(seed)
    build_summary(FINAL, settings)
    write_config(CONFIG, config_content(bootstrap={"resamples": 501}))
    with pytest.raises(ValidationError):
        build_summary(FINAL, load_settings(CONFIG))


def test_unpaired_exports_stop_the_report(settings: EvalSettings) -> None:
    key = (*GRAPH, 1060, 5)
    write_final(settings, {key: {"condition_key": "f" * 16}})
    with pytest.raises(ValidationError):
        build_summary(FINAL, settings)


def test_check_detects_any_changed_byte(settings: EvalSettings) -> None:
    write_final(settings)
    assert report.main([]) == 0
    assert report.main(["--check"]) == 0
    published = [Path("artifacts/m6") / n for n in ("report.md", "summary.csv", "summary.json")]
    for path in published:
        content = path.read_bytes()
        middle = len(content) // 2
        path.write_bytes(content[:middle] + bytes([content[middle] ^ 1]) + content[middle + 1 :])
        assert report.main(["--check"]) == 1, path
        path.write_bytes(content)
    assert report.main(["--check"]) == 0

    # An export that changed with its hash still gives other results than the published ones.
    path = FINAL / "seed-1060" / "attempts.csv"
    good = path.read_bytes()
    path.write_bytes(good.replace(b",success,", b",slip_during_lift,", 1))
    assert report.main(["--check"]) == 1
    rehash(path.parent, path.name)
    assert report.main(["--check"]) == 1
    path.write_bytes(good)
    rehash(path.parent, path.name)
    assert report.main(["--check"]) == 0
    published[0].unlink()
    assert report.main(["--check"]) == 1
