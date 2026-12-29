"""Checklist 3.4: the declared sweep, its selection rule, freeze checks and trial log.

Expected values come from the unpublished M3 specification. .pipeline/measure is not a package, so
m3_common.py is loaded by path.
"""

import csv
import hashlib
import importlib.util
import itertools
import json
import math
import os
import subprocess
import sys
import tomllib
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / ".pipeline" / "measure" / "m3_common.py"
CONFIG = ROOT / "configs" / "m3_sweep.toml"
FIELDS = ["trial_key", "label", "steps"]
META = {"schema_version": 1, "commit": "abc", "config_sha256": "00"}


@pytest.fixture(scope="module")
def common() -> Any:
    assert MODULE.is_file(), f"{MODULE} is missing"
    spec = importlib.util.spec_from_file_location("m3_common", MODULE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["m3_common"] = module  # dataclasses looks its module up by name
    spec.loader.exec_module(module)
    return module


def combo(
    common: Any,
    *,
    n: int = 20,
    ms: int = 18,
    mc: int = 20,
    gs: int = 4,
    slips: int = 12,
    gc: int = 17,
    steps: tuple[float, float] = (100.0, 150.0),
    returns: tuple[float, float] = (0.8, 0.8),
    mass: float = 0.9,
    friction: float = 0.30,
    setting: str = "A",
) -> Any:
    """A qualifying combo unless changed. `steps` and `returns` are matte standard, cautious.

    Default slack, n = 20: ms 18/20 - 4/5 = 1/10; gs 2/5 - 4/20 = 1/5; slips 12/16 - 1/2 = 1/4;
    gc 17/20 - 7/10 = 3/20; mc 20/20 - 4/5 = 1/5. The smallest is 1/10.
    """
    cell = common.CellSummary
    return common.Combo(
        mass_kg=mass,
        sliding_friction=friction,
        setting=setting,
        matte_standard=cell(n, ms, 0, steps[0], returns[0]),
        matte_cautious=cell(n, mc, 0, steps[1], returns[1]),
        glossy_standard=cell(n, gs, slips, 90.0, 0.1),
        glossy_cautious=cell(n, gc, 0, 160.0, 0.7),
    )


# Declaration


def test_sweep_declaration_matches_the_brief() -> None:
    config = tomllib.loads(CONFIG.read_text())
    quarter = 0.7853981633974483  # pi / 4
    assert config == {
        "schema_version": 1,
        "candidate_set_version": "lift-grasp-1",
        "seeds": list(range(1020, 1040)),
        "candidates": ["standard_0", "cautious_0"],
        "pose": {"x_m": [-0.03, 0.03], "y_m": [-0.03, 0.03], "yaw_rad": [-quarter, quarter]},
        "matte": {"mass": "compiled_default", "sliding_friction": 1.0},
        "glossy": {
            "mass_kg": [0.6, 0.9, 1.2],
            "sliding_friction": [0.20, 0.25, 0.30, 0.35, 0.40],
        },
        "common": {
            "approach_height_m": 0.10,
            "descend_speed_m": 0.04,
            "lift_height_m": 0.06,
            "hold_steps": 20,
        },
        "grasp_setting": [
            {
                "name": name,
                "standard_lift_speed_m": standard_speed,
                "standard_dwell_steps": standard_dwell,
                "cautious_lift_speed_m": cautious_speed,
                "cautious_dwell_steps": cautious_dwell,
            }
            for name, standard_speed, standard_dwell, cautious_speed, cautious_dwell in (
                ("A", 0.04, 4, 0.010, 12),
                ("B", 0.05, 2, 0.0075, 15),
                ("C", 0.03, 6, 0.010, 12),
            )
        ],
        "thresholds": {
            "matte_standard_success_min": 0.80,
            "glossy_standard_success_max": 0.40,
            "glossy_standard_slip_share_above": 0.50,
            "glossy_cautious_success_min": 0.70,
            "matte_cautious_success_min": 0.80,
        },
        "selection": {
            "rule": "largest worst-case slack",
            "ties": ["lower mass", "higher friction", "setting order A, B, C"],
        },
    }


@pytest.mark.parametrize("seed", [1020, 1039, 2000])
def test_pose_is_drawn_from_the_trial_seed(common: Any, seed: int) -> None:
    rng = np.random.default_rng([seed, 1])
    # uniform(a, b) = a + (b - a) * u, drawn in the order x, y, yaw
    x, y, yaw = (-half + 2 * half * rng.random() for half in (0.03, 0.03, math.pi / 4))
    pose = common.sample_pose(seed)
    assert (pose.x, pose.y, pose.yaw) == pytest.approx((x, y, yaw), abs=1e-12)
    assert common.sample_pose(seed) == pose


def test_poses_stay_in_range_and_differ(common: Any) -> None:
    poses = [common.sample_pose(seed) for seed in range(2000, 2100)]
    assert len({(p.x, p.y, p.yaw) for p in poses}) == 100
    assert all(max(abs(p.x), abs(p.y)) <= 0.03 and abs(p.yaw) <= math.pi / 4 for p in poses)


# Wilson interval


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [
        # z^2 = 3.841459. At 0 of n the bounds are 0 and z^2/(n + z^2) = 3.841459/13.841459.
        (0, 10, 0.0, 0.277533),
        # At n of n they are n/(n + z^2) = 100/103.841459 and 1.
        (100, 100, 0.963007, 1.0),
        # Centre 0.5, half width z*sqrt(0.025 + z^2/400)/(1 + z^2/10) = 0.263407
        (5, 10, 0.236593, 0.763407),
        # Centre (0.8 + 0.019207)/1.038415 = 0.788902, half width
        # 1.959964*sqrt(0.0016 + 0.0000960365)/1.038415 = 0.077731
        (80, 100, 0.711171, 0.866633),
    ],
)
def test_wilson_interval(common: Any, successes: int, n: int, low: float, high: float) -> None:
    assert common.wilson95(successes, n) == pytest.approx((low, high), abs=2e-6)


# Slack and qualification


def test_slack_is_the_smallest_margin_as_a_fraction(common: Any) -> None:
    value = common.slack(combo(common))
    assert isinstance(value, Fraction)
    assert value == Fraction(1, 10)
    assert common.qualifies(combo(common))


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"ms": 17}, Fraction(1, 20)),  # 17/20 - 4/5
        ({"gs": 7, "slips": 13}, Fraction(1, 20)),  # 2/5 - 7/20; slips 13/13
        ({"slips": 9}, Fraction(1, 16)),  # 9/16 - 1/2
        ({"gc": 15}, Fraction(1, 20)),  # 15/20 - 7/10
        ({"mc": 17}, Fraction(1, 20)),  # 17/20 - 4/5
    ],
)
def test_each_margin_can_be_the_smallest(
    common: Any, change: dict[str, int], expected: Fraction
) -> None:
    assert common.slack(combo(common, **change)) == expected


@pytest.mark.parametrize(
    "change",
    [
        {"ms": 16},  # 16/20 = 0.80
        {"gs": 8, "slips": 12},  # 8/20 = 0.40
        {"gc": 14},  # 14/20 = 0.70
        {"mc": 16},  # 16/20 = 0.80
    ],
)
def test_a_threshold_met_exactly_qualifies(common: Any, change: dict[str, int]) -> None:
    candidate = combo(common, **change)
    assert common.slack(candidate) == 0
    assert common.qualifies(candidate)


@pytest.mark.parametrize(
    "change",
    [
        {"ms": 15},
        {"gs": 9, "slips": 11},
        {"slips": 7},  # 7 of 16 failures
        {"gc": 13},
        {"mc": 15},
    ],
)
def test_each_threshold_missed_alone_disqualifies(common: Any, change: dict[str, int]) -> None:
    candidate = combo(common, **change)
    assert common.slack(candidate) < 0
    assert not common.qualifies(candidate)
    assert common.select([candidate]) is None


def test_slip_share_must_be_above_one_half(common: Any) -> None:
    half = combo(common, gs=4, slips=8)  # 8 of 16 failures
    assert common.slack(half) == 0
    assert not common.qualifies(half)
    assert common.select([half]) is None
    # 8 of 15 failures: 8/15 - 1/2 = 1/30
    above = combo(common, gs=5, slips=8)
    assert common.slack(above) == Fraction(1, 30)
    assert common.qualifies(above)


def test_no_glossy_standard_failure_disqualifies(common: Any) -> None:
    never_fails = combo(common, gs=20, slips=0)
    assert common.slack(never_fails) is None
    assert not common.qualifies(never_fails)
    assert common.select([never_fails]) is None
    assert common.select([never_fails, combo(common)]) == combo(common)


@pytest.mark.parametrize(
    ("steps", "returns", "expected"),
    [
        ((100.0, 101.0), (0.8, 0.8), True),  # slower only
        ((100.0, 100.0), (0.8, 0.79), True),  # lower return only
        ((100.0, 101.0), (0.8, 0.9), True),  # slower with a higher return
        ((100.0, 99.0), (0.8, 0.79), True),  # faster with a lower return
        ((100.0, 100.0), (0.8, 0.8), False),
        ((100.0, 99.0), (0.8, 0.9), False),
    ],
)
def test_matte_cautious_must_be_slower_or_return_less(
    common: Any,
    steps: tuple[float, float],
    returns: tuple[float, float],
    expected: bool,
) -> None:
    assert common.qualifies(combo(common, steps=steps, returns=returns)) is expected


# Selection


def assert_selected(common: Any, winner: Any, *others: Any) -> None:
    """The winner must not depend on input order."""
    for order in itertools.permutations([winner, *others]):
        assert common.select(list(order)) == winner


def test_largest_slack_wins_over_every_tie_break(common: Any) -> None:
    # 1/10 against 1/20, although the other has lower mass, higher friction and setting A
    winner = combo(common, mass=1.2, friction=0.20, setting="C")
    assert_selected(common, winner, combo(common, ms=17, mass=0.6, friction=0.40, setting="A"))


def test_a_larger_slack_that_does_not_qualify_is_ignored(common: Any) -> None:
    fast = combo(common, ms=19, gc=18, mass=0.6, steps=(100.0, 100.0))
    assert common.slack(fast) > common.slack(combo(common))
    assert_selected(common, combo(common), fast)


def test_first_tie_break_is_lower_mass(common: Any) -> None:
    winner = combo(common, mass=0.6, friction=0.20, setting="C")
    assert_selected(common, winner, combo(common, mass=0.9, friction=0.40, setting="A"))


def test_second_tie_break_is_higher_friction(common: Any) -> None:
    winner = combo(common, friction=0.35, setting="C")
    assert_selected(common, winner, combo(common, friction=0.30, setting="A"))


def test_third_tie_break_is_setting_order(common: Any) -> None:
    a, b, c = (combo(common, setting=name) for name in "ABC")
    assert_selected(common, a, b, c)
    assert_selected(common, b, c)


def test_nothing_is_selected_when_nothing_qualifies(common: Any) -> None:
    assert common.select([]) is None
    assert common.select([combo(common, ms=15), combo(common, gc=13)]) is None


# Committed and frozen


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary repository in which config.toml is frozen and committed."""
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)  # so that git cannot reach the real repository
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "--quiet", "--template=")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.invalid")
    (root / "config.toml").write_text("value = 1\n")
    freeze(root)
    commit(root)
    return root


def git(root: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)


def commit(root: Path) -> None:
    git(root, "add", "--all")
    git(root, "commit", "--quiet", "--message", "test")


def freeze(root: Path) -> None:
    digest = hashlib.sha256((root / "config.toml").read_bytes()).hexdigest()
    (root / ".pipeline").mkdir(exist_ok=True)
    (root / ".pipeline" / "frozen.sha256").write_text(f"{digest}  config.toml\n")


def test_a_committed_and_frozen_file_is_accepted(common: Any, repo: Path) -> None:
    assert common.require_committed_and_frozen(repo, "config.toml") is None


def assert_refused(common: Any, root: Path, path: str = "config.toml") -> None:
    with pytest.raises(common.RefusedError):
        common.require_committed_and_frozen(root, path)


def test_a_file_missing_from_the_manifest_is_refused(common: Any, repo: Path) -> None:
    (repo / "other.toml").write_text("value = 1\n")  # same content as the frozen file
    commit(repo)
    assert_refused(common, repo, "other.toml")


def test_a_similar_path_in_the_manifest_does_not_count(common: Any, repo: Path) -> None:
    manifest = repo / ".pipeline" / "frozen.sha256"
    manifest.write_text(manifest.read_text().replace("config.toml", "old/config.toml"))
    commit(repo)
    assert_refused(common, repo)


def test_a_missing_manifest_is_refused(common: Any, repo: Path) -> None:
    (repo / ".pipeline" / "frozen.sha256").unlink()
    commit(repo)
    assert_refused(common, repo)


def test_a_committed_change_after_the_freeze_is_refused(common: Any, repo: Path) -> None:
    (repo / "config.toml").write_text("value = 2\n")
    commit(repo)
    assert_refused(common, repo)


def test_an_uncommitted_change_is_refused(common: Any, repo: Path) -> None:
    """The manifest matches the new content here, so only the commit check can catch it."""
    (repo / "config.toml").write_text("value = 2\n")
    freeze(repo)
    git(repo, "add", ".pipeline")
    git(repo, "commit", "--quiet", "--message", "manifest only")
    assert_refused(common, repo)
    git(repo, "add", "config.toml")  # staged is not committed
    assert_refused(common, repo)


def test_an_untracked_file_is_refused(common: Any, repo: Path) -> None:
    git(repo, "rm", "--quiet", "--cached", "config.toml")
    git(repo, "commit", "--quiet", "--message", "untrack")
    assert (repo / "config.toml").is_file()
    assert_refused(common, repo)


def test_a_missing_file_is_refused(common: Any, repo: Path) -> None:
    (repo / "config.toml").unlink()
    assert_refused(common, repo)


def test_a_directory_without_git_is_refused(common: Any, repo: Path, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.toml").write_text("value = 1\n")
    freeze(plain)
    assert_refused(common, plain)


# Trial log


@pytest.fixture
def paths(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "trials.csv", tmp_path / "meta.json"


def trial(key: str, steps: int = 100) -> dict[str, Any]:
    return {"trial_key": key, "label": "success", "steps": steps}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def test_metadata_is_written_before_the_first_trial(common: Any, paths: tuple[Path, Path]) -> None:
    log = common.TrialLog(*paths, META, FIELDS)
    assert log.finished == set()
    assert json.loads(paths[1].read_text()) == META


def test_each_trial_is_on_disk_when_append_returns(common: Any, paths: tuple[Path, Path]) -> None:
    log = common.TrialLog(*paths, META, FIELDS)
    for count, key in enumerate(("a", "b"), start=1):
        log.append(trial(key))
        assert [row["trial_key"] for row in read_rows(paths[0])] == ["a", "b"][:count]
    assert log.finished == {"a", "b"}
    assert read_rows(paths[0])[0] == {"trial_key": "a", "label": "success", "steps": "100"}


def test_a_duplicate_trial_is_rejected(common: Any, paths: tuple[Path, Path]) -> None:
    log = common.TrialLog(*paths, META, FIELDS)
    log.append(trial("a"))
    before = paths[0].read_bytes()
    with pytest.raises(ValueError):
        log.append(trial("a", steps=5))
    with pytest.raises(ValueError):
        common.TrialLog(*paths, META, FIELDS).append(trial("a", steps=5))
    assert paths[0].read_bytes() == before


def test_reopening_with_the_same_metadata_resumes(common: Any, paths: tuple[Path, Path]) -> None:
    common.TrialLog(*paths, META, FIELDS).append(trial("a"))
    log = common.TrialLog(*paths, dict(reversed(META.items())), FIELDS)  # key order is irrelevant
    assert log.finished == {"a"}
    log.append(trial("b"))
    assert [row["trial_key"] for row in read_rows(paths[0])] == ["a", "b"]


@pytest.mark.parametrize("torn", ["b", "b,succ", "b,success,10"])
def test_a_torn_last_line_is_dropped(common: Any, paths: tuple[Path, Path], torn: str) -> None:
    """The third case has every column but no newline: 100 may have been cut to 10."""
    common.TrialLog(*paths, META, FIELDS).append(trial("a"))
    with paths[0].open("a", newline="") as file:
        file.write(torn)
    log = common.TrialLog(*paths, META, FIELDS)
    assert log.finished == {"a"}
    log.append(trial("b"))
    assert [(row["trial_key"], row["steps"]) for row in read_rows(paths[0])] == [
        ("a", "100"),
        ("b", "100"),
    ]


@pytest.mark.parametrize("change", [{"commit": "def"}, {"config_sha256": "11"}, {"extra": 1}])
def test_different_metadata_is_refused(
    common: Any, paths: tuple[Path, Path], change: dict[str, Any]
) -> None:
    common.TrialLog(*paths, META, FIELDS).append(trial("a"))
    before = [path.read_bytes() for path in paths]
    with pytest.raises(common.RefusedError):
        common.TrialLog(*paths, META | change, FIELDS)
    assert [path.read_bytes() for path in paths] == before
