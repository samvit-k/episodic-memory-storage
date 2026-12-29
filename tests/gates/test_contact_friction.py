"""Checklist 2.4: effective pad-cube friction during a grasp.

Reads artifacts/m2/contact_friction.json, written by .pipeline/measure/contact_friction.py, and
recomputes every criterion from the raw contact entries. Expected values:

- matte 1.0 and glossy 0.30: the cube has the higher priority, so its own friction applies;
- glossy without priority 2.0: equal priorities take the maximum, max(0.30, pad 2.0) = 2.0.
"""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts" / "m2" / "contact_friction.json"
LIFT = ROOT / "src" / "episodic_memory" / "adapters" / "lift"

M2_TEST_SEED = 0
M2_TEST_GLOSSY_MASS_KG = 0.9
TOLERANCE = 1e-6

EXPECTED_PAD_SLIDING = {"matte": 1.0, "glossy": 0.30, "glossy_no_priority": 2.0}
CONFIGURED_SLIDING = {"matte": 1.0, "glossy": 0.30, "glossy_no_priority": 0.30}
CUBE_PRIORITY = {"matte": 1, "glossy": 1, "glossy_no_priority": 0}
# Table friction is 1.0 at priority 0. Without cube priority: max(0.30, 1.0) = 1.0.
EXPECTED_TABLE_SLIDING = {"matte": 1.0, "glossy": 0.30, "glossy_no_priority": 1.0}
CASES = list(EXPECTED_PAD_SLIDING)


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    assert ARTIFACT.is_file(), (
        f"{ARTIFACT} is missing; run uv run python .pipeline/measure/contact_friction.py"
    )
    loaded = json.loads(ARTIFACT.read_text())
    assert isinstance(loaded, dict)
    return loaded


def case_of(report: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [case for case in report["cases"] if case["name"] == name]
    assert len(matches) == 1, f"expected one case {name}, found {len(matches)}"
    return matches[0]


def test_has_exactly_the_three_cases(report: dict[str, Any]) -> None:
    assert sorted(case["name"] for case in report["cases"]) == sorted(CASES)


def test_sources_are_current(report: dict[str, Any]) -> None:
    current = {
        name: hashlib.sha256((LIFT / name).read_bytes()).hexdigest()
        for name in ("env.py", "physics.py")
    }
    assert report["source_sha256"] == current, "stale artifact: measure again"


def test_versions_match_the_pinned_install(report: dict[str, Any]) -> None:
    versions = report["versions"]
    assert versions["mujoco"] == version("mujoco") == "3.3.0"
    assert versions["robosuite"] == version("robosuite") == "1.5.2"
    assert versions["numpy"] == version("numpy")
    # sys.version starts with platform.python_version(), so either form is accepted.
    assert versions["python"].split()[0] == platform.python_version()


def test_header_is_reproducible(report: dict[str, Any]) -> None:
    assert report["schema_version"]
    assert ".pipeline/measure/contact_friction.py" in report["command"]
    assert report["seed"] == M2_TEST_SEED
    assert report["tolerance"] == TOLERANCE
    assert report["sampling"]
    assert len(report["cube_half_size_m"]) == 3
    assert all(0.020 <= half <= 0.022 for half in report["cube_half_size_m"])


@pytest.mark.parametrize("name", CASES)
def test_case_configuration(report: dict[str, Any], name: str) -> None:
    case = case_of(report, name)
    a, b, c = report["cube_half_size_m"]
    # Matte keeps the default mass of a box of density 1000: 1000 * (2a)(2b)(2c) = 8000abc
    mass = 8000 * a * b * c if name == "matte" else M2_TEST_GLOSSY_MASS_KG
    assert case["mass_kg"] == pytest.approx(mass, rel=1e-6)
    assert case["configured_sliding"] == CONFIGURED_SLIDING[name]
    assert case["expected_sliding"] == EXPECTED_PAD_SLIDING[name]
    assert case["cube_priority"] == CUBE_PRIORITY[name]


@pytest.mark.parametrize("name", CASES)
def test_every_pad_contact_has_the_expected_friction(report: dict[str, Any], name: str) -> None:
    entries = case_of(report, name)["pad_cube"]["entries"]
    assert entries, "no pad-cube contact was measured"
    expected = EXPECTED_PAD_SLIDING[name]
    # not (x <= tol) rather than x > tol, so that NaN counts as wrong.
    wrong = [
        entry
        for entry in entries
        if not all(abs(slide - expected) <= TOLERANCE for slide in entry[3:5])
    ]
    assert wrong == [], f"{len(wrong)} of {len(entries)} entries differ from {expected}"


@pytest.mark.parametrize("name", CASES)
def test_both_pads_touch_the_cube(report: dict[str, Any], name: str) -> None:
    case = case_of(report, name)
    pads_by_step: dict[int, set[str]] = {}
    for step, _phase, pad, _slide1, _slide2 in case["pad_cube"]["entries"]:
        assert pad in ("left", "right")
        pads_by_step.setdefault(step, set()).add(pad)
    seen = set().union(*pads_by_step.values())
    assert seen == {"left", "right"}
    # A grasp holds the cube between both pads at the same moment.
    both = sum(pads == {"left", "right"} for pads in pads_by_step.values())
    assert both >= 1
    assert case["both_pads_contact_steps"] == both


@pytest.mark.parametrize("name", CASES)
def test_pad_summary_agrees_with_entries(report: dict[str, Any], name: str) -> None:
    group = case_of(report, name)["pad_cube"]
    entries = group["entries"]
    slides = [slide for entry in entries for slide in entry[3:5]]
    assert group["count"] == len(entries)
    assert group["count_left"] == sum(entry[2] == "left" for entry in entries)
    assert group["count_right"] == sum(entry[2] == "right" for entry in entries)
    assert group["min_sliding"] == min(slides)
    assert group["max_sliding"] == max(slides)
    error = max(abs(slide - EXPECTED_PAD_SLIDING[name]) for slide in slides)
    assert group["max_abs_error"] == pytest.approx(error, abs=1e-12)


@pytest.mark.parametrize("name", CASES)
def test_table_friction_is_reported(report: dict[str, Any], name: str) -> None:
    group = case_of(report, name)["table_cube"]
    assert group["count"] > 0
    assert group["condim"]
    expected = EXPECTED_TABLE_SLIDING[name]
    assert group["min_sliding"] == pytest.approx(expected, abs=TOLERANCE)
    assert group["max_sliding"] == pytest.approx(expected, abs=TOLERANCE)


@pytest.mark.parametrize("name", ["matte", "glossy"])
def test_finger_mesh_contacts_also_use_the_cube_friction(report: dict[str, Any], name: str) -> None:
    group = case_of(report, name)["finger_mesh_cube"]
    assert group["count"] >= 0
    if group["count"]:
        expected = EXPECTED_PAD_SLIDING[name]
        assert group["min_sliding"] == pytest.approx(expected, abs=TOLERANCE)
        assert group["max_sliding"] == pytest.approx(expected, abs=TOLERANCE)


def test_recorded_verdict_is_pass(report: dict[str, Any]) -> None:
    """The verdict must agree with the entries, which the tests above judge on their own."""
    assert report["passed"] is True
