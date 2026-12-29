"""Checklist 3.5: the held-out candidate-contrast gate, Decision 7.

Recomputes every number from artifacts/m3/gate_trials.csv, written by .pipeline/measure/m3_gate.py,
and compares it with artifacts/m3/gate.json. The recorded `passed` values are only checked against
that result, never used to reach it. Nothing is simulated.
"""

import csv
import hashlib
import json
import math
import re
import tomllib
from collections import Counter
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "m3"
REGIMES = ROOT / "configs" / "regimes.toml"
SWEEP_CONFIG = ROOT / "configs" / "m3_sweep.toml"

SEEDS = list(range(2000, 2100))
STEP_LIMIT = 500
HOLD_STEPS = 20
CELLS = {
    "matte_standard": ("matte", "standard_0"),
    "matte_cautious": ("matte", "cautious_0"),
    "glossy_standard": ("glossy", "standard_0"),
    "glossy_cautious": ("glossy", "cautious_0"),
}
FAILURE_PENALTY = {
    "slip_during_lift": 0.10,
    "drop_after_lift": 0.20,
    "missed_grasp": 0.10,
    "collision": 0.10,
    "timeout": 0.10,
}
LABELS = {"success", *FAILURE_PENALTY}
SAME_FOR_A_SEED = ("cube_x_m", "cube_y_m", "cube_yaw_rad", "half_x_m", "half_y_m", "half_z_m")
# Files that decide what a trial does and how it is counted. gate.json may list more.
REQUIRED_SOURCES = {
    "src/episodic_memory/adapters/lift/env.py",
    "src/episodic_memory/adapters/lift/physics.py",
    "src/episodic_memory/adapters/lift/executor.py",
    "src/episodic_memory/adapters/lift/outcome.py",
    "src/episodic_memory/policies/scripted_grasp.py",
    ".pipeline/measure/m3_common.py",
    ".pipeline/measure/m3_gate.py",
}

Row = dict[str, str]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    path = ARTIFACTS / "gate.json"
    assert path.is_file(), f"{path} is missing; the gate has not run"
    loaded = json.loads(path.read_text())
    assert isinstance(loaded, dict)
    return loaded


@pytest.fixture(scope="module")
def trials() -> list[Row]:
    path = ARTIFACTS / "gate_trials.csv"
    assert path.is_file(), f"{path} is missing; the gate has not run"
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture(scope="module")
def regimes() -> dict[str, Any]:
    assert REGIMES.is_file(), f"{REGIMES} is missing; the sweep selected nothing"
    return tomllib.loads(REGIMES.read_text())


def cell(trials: list[Row], name: str) -> list[Row]:
    finish, candidate_id = CELLS[name]
    return [r for r in trials if (r["finish"], r["candidate_id"]) == (finish, candidate_id)]


def successes(rows: list[Row]) -> int:
    return sum(r["label"] == "success" for r in rows)


def success_rate(rows: list[Row]) -> Fraction:
    return Fraction(successes(rows), len(rows))


def slip_share(rows: list[Row]) -> Fraction:
    """Slips as a share of failures. Without failures nothing slipped, so the share is 0."""
    failures = len(rows) - successes(rows)
    slips = sum(r["label"] == "slip_during_lift" for r in rows)
    return Fraction(slips, failures) if failures else Fraction(0)


def mean(rows: list[Row], column: str) -> float:
    return math.fsum(float(r[column]) for r in rows) / len(rows)


def wilson95(count: int, n: int) -> tuple[float, float]:
    z = 1.959964
    p = count / n
    scale = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return centre - half, centre + half


# The trials


def test_has_exactly_the_declared_trials(trials: list[Row]) -> None:
    assert len(trials) == 400
    assert len({r["trial_key"] for r in trials}) == 400
    for name in CELLS:
        assert sorted(int(r["seed"]) for r in cell(trials, name)) == SEEDS, name


def test_size_and_pose_are_paired_across_cells(trials: list[Row]) -> None:
    by_seed: dict[int, set[tuple[str, ...]]] = {}
    for r in trials:
        by_seed.setdefault(int(r["seed"]), set()).add(tuple(r[c] for c in SAME_FOR_A_SEED))
    assert [seed for seed, seen in by_seed.items() if len(seen) != 1] == []
    assert len(set().union(*by_seed.values())) == 100  # and every seed is a different cube


def test_poses_come_from_the_seed(trials: list[Row]) -> None:
    for r in trials:
        rng = np.random.default_rng([int(r["seed"]), 1])
        expected = [-half + 2 * half * rng.random() for half in (0.03, 0.03, math.pi / 4)]
        actual = [float(r[c]) for c in SAME_FOR_A_SEED[:3]]
        assert actual == pytest.approx(expected, abs=1e-9), r["trial_key"]


def test_trials_use_the_frozen_regimes(trials: list[Row], regimes: dict[str, Any]) -> None:
    assert {r["setting"] for r in trials} == {regimes["grasp"]["name"]}
    for r in trials:
        half = [float(r[c]) for c in SAME_FOR_A_SEED[3:]]
        assert all(0.020 <= h <= 0.022 for h in half)
        if r["finish"] == "matte":
            # Default mass of a box of density 1000: 1000 * (2a)(2b)(2c) = 8000abc
            expected = (8000 * math.prod(half), 1.0)
        else:
            expected = (regimes["glossy"]["mass_kg"], regimes["glossy"]["sliding_friction"])
        actual = (float(r["mass_kg"]), float(r["sliding_friction"]))
        assert actual == pytest.approx(expected, rel=1e-6), r["trial_key"]


def test_each_trial_is_consistent(trials: list[Row]) -> None:
    """Successes meet the label rules, and returns equal the frozen formula."""
    for r in trials:
        key, label = r["trial_key"], r["label"]
        assert label in LABELS, key
        height, steps = float(r["max_cube_height_m"]), int(r["steps"])
        assert 1 <= steps <= STEP_LIMIT, key
        if label == "success":
            assert r["grasp_established"].lower() in ("true", "1"), key
            assert int(r["hold_steps"]) == HOLD_STEPS, key
            assert (r["final_phase"], r["end_reason"]) == ("done", "completed"), key
            assert height > 0.04, key
        base = 0.95 if label == "success" else -FAILURE_PENALTY[label]
        fraction = min(max(height / 0.04, 0.0), 1.0)
        expected = base + 0.05 * fraction - 0.05 * steps / STEP_LIMIT
        assert float(r["return_value"]) == pytest.approx(expected, abs=1e-6), key


# The report


@pytest.mark.parametrize("name", CELLS)
def test_cell_summary_agrees_with_the_trials(
    report: dict[str, Any], trials: list[Row], name: str
) -> None:
    assert set(report["cells"]) == set(CELLS)
    rows, summary = cell(trials, name), report["cells"][name]
    labels = Counter(r["label"] for r in rows)
    assert summary["n"] == len(rows) == 100
    assert summary["successes"] == labels["success"]
    assert {label: n for label, n in summary["labels"].items() if n} == dict(labels)
    assert summary["success_rate"] == pytest.approx(labels["success"] / 100, abs=1e-12)
    assert summary["wilson95"] == pytest.approx(wilson95(labels["success"], 100), abs=1e-6)
    assert summary["mean_steps"] == pytest.approx(mean(rows, "steps"), abs=1e-9)
    assert summary["mean_return"] == pytest.approx(mean(rows, "return_value"), abs=1e-9)


def test_reported_slip_share_agrees_with_the_trials(
    report: dict[str, Any], trials: list[Row]
) -> None:
    expected = float(slip_share(cell(trials, "glossy_standard")))
    assert report["slip_share"] == pytest.approx(expected, abs=1e-12)


def test_recorded_verdicts_are_all_pass(report: dict[str, Any]) -> None:
    """The tests below judge the trials on their own; the record must say the same."""
    assert len(report["criteria"]) == 6
    assert len({criterion["name"] for criterion in report["criteria"]}) == 6
    for criterion in report["criteria"]:
        assert {"name", "value", "threshold", "passed"} <= set(criterion)
        assert criterion["passed"] is True, criterion["name"]
    assert report["passed"] is True


def test_recorded_criteria_agree_with_the_trials(report: dict[str, Any], trials: list[Row]) -> None:
    """Matched by value and threshold: the plan does not fix the names or the sixth value."""
    recorded = [(c["value"], c["threshold"]) for c in report["criteria"]]
    for value, threshold in (
        (success_rate(cell(trials, "matte_standard")), 0.80),
        (success_rate(cell(trials, "glossy_standard")), 0.40),
        (slip_share(cell(trials, "glossy_standard")), 0.50),
        (success_rate(cell(trials, "glossy_cautious")), 0.70),
        (success_rate(cell(trials, "matte_cautious")), 0.80),
    ):
        expected = pytest.approx((float(value), threshold), abs=1e-12)
        found = [pair for pair in recorded if pair == expected]
        assert found, f"no criterion records {float(value)} against {threshold}"
        recorded.remove(found[0])


# Decision 7, from the trials alone


def test_matte_standard_succeeds(trials: list[Row]) -> None:
    assert success_rate(cell(trials, "matte_standard")) >= Fraction(80, 100)


def test_glossy_standard_fails(trials: list[Row]) -> None:
    assert success_rate(cell(trials, "glossy_standard")) <= Fraction(40, 100)


def test_glossy_standard_fails_mostly_by_slipping(trials: list[Row]) -> None:
    assert slip_share(cell(trials, "glossy_standard")) > Fraction(1, 2)


def test_glossy_cautious_succeeds(trials: list[Row]) -> None:
    assert success_rate(cell(trials, "glossy_cautious")) >= Fraction(70, 100)


def test_matte_cautious_succeeds(trials: list[Row]) -> None:
    assert success_rate(cell(trials, "matte_cautious")) >= Fraction(80, 100)


def test_matte_cautious_is_slower_or_returns_less(trials: list[Row]) -> None:
    standard, cautious = cell(trials, "matte_standard"), cell(trials, "matte_cautious")
    slower = mean(cautious, "steps") > mean(standard, "steps")
    assert slower or mean(cautious, "return_value") < mean(standard, "return_value")


# Provenance


def test_sources_are_current(report: dict[str, Any]) -> None:
    recorded = report["source_sha256"]
    assert set(recorded) >= REQUIRED_SOURCES
    stale = [
        name
        for name, digest in recorded.items()
        if not (ROOT / name).is_file() or sha256(ROOT / name) != digest
    ]
    assert stale == [], "these files changed after the gate ran"


def test_trials_and_regimes_are_current(report: dict[str, Any]) -> None:
    assert report["trials_sha256"] == sha256(ARTIFACTS / "gate_trials.csv")
    assert report["regimes_sha256"] == sha256(REGIMES)


def test_regimes_come_from_the_recorded_sweep(regimes: dict[str, Any]) -> None:
    assert REGIMES.read_bytes() == (ARTIFACTS / "regimes.toml").read_bytes()
    recorded = set(re.findall(r"\b[0-9a-f]{64}\b", REGIMES.read_text()))
    assert {sha256(SWEEP_CONFIG), sha256(ARTIFACTS / "sweep.csv")} <= recorded
    declared = tomllib.loads(SWEEP_CONFIG.read_text())
    assert regimes["glossy"]["mass_kg"] in declared["glossy"]["mass_kg"]
    assert regimes["glossy"]["sliding_friction"] in declared["glossy"]["sliding_friction"]
    settings = {entry["name"]: entry for entry in declared["grasp_setting"]}
    assert regimes["grasp"] == settings[regimes["grasp"]["name"]]


def test_header_is_reproducible(report: dict[str, Any]) -> None:
    assert report["schema_version"] == 1
    assert ".pipeline/measure/m3_gate.py" in report["command"]
    assert re.fullmatch(r"[0-9a-f]{40}", report["commit"])
    assert report["versions"]["mujoco"] == version("mujoco") == "3.3.0"
    assert report["versions"]["robosuite"] == version("robosuite") == "1.5.2"
    assert report["steps_per_second"] > 0
    assert (ARTIFACTS / "gate_meta.json").is_file()
