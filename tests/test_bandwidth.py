"""Checklist 6.1, bandwidth: leave-one-out predictions, the support rule and the choice."""

import dataclasses
import json
import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from eval_helpers import (
    CONFIG,
    commit_all,
    config_content,
    fake_lift,
    make_repository,
    percentile,
    read_csv,
    sha256,
    write_config,
    write_csv,
)
from lift_helpers import FakeLift, slippery
from memory_helpers import (
    Attempt,
    calibration_attempts,
    fill,
    lift_candidate,
    lift_context,
    make_config,
    make_outcome,
    random_attempts,
    reference_evidence,
)

from episodic_memory import EpisodicMemory
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.evaluation import bandwidth
from episodic_memory.evaluation.bandwidth import (
    BandwidthResult,
    LeftOut,
    Prediction,
    choose_bandwidth,
    evaluate_grid,
    predict_left_out,
)
from episodic_memory.evaluation.evidence_sources import LeaveOneOut
from episodic_memory.storage.sqlite_store import SqliteStore

GRID = (0.25, 0.5, 0.75, 1.0, 1.5)
FIELDS = (
    "seed decision_id bandwidth finish family predicted_success succeeded support "
    "same_finish_support"
).split()


def stored(directory: Path, attempts: list[Attempt]) -> tuple[SqliteStore, list[LeftOut]]:
    path, config = directory / "store.sqlite", make_config("base")
    ids = fill(EpisodicMemory.open(path, config), attempts)
    records = [
        LeftOut(i, a.context, a.candidate, a.outcome.label == "success")
        for i, a in zip(ids, attempts, strict=True)
    ]
    return SqliteStore(path, config), records


def predict(directory: Path, attempts: list[Attempt], h: float) -> tuple[Prediction, ...]:
    store, records = stored(directory, attempts)
    return predict_left_out(store, make_config("vector"), records, h)


# --- Leaving one out ------------------------------------------------------------------------------


def test_the_left_out_record_is_never_returned(tmp_path: Path) -> None:
    attempts = random_attempts(5, 40)
    store, records = stored(tmp_path, attempts)
    encoder = FeatureEncoder(LIFT_FEATURE_SCHEMA)
    for record in records:
        query = encoder.encode(record.context, record.candidate)
        left = LeaveOneOut(store, record.decision_id)
        others = store.search(query, limit=100, cutoff=40, exclude=(record.decision_id,))
        assert len(others) == 39
        assert left.search(query, limit=100, cutoff=40) == others
        # The limit is applied after the exclusion, so no slot is lost.
        assert left.search(query, limit=16, cutoff=40) == others[:16]
        assert (
            left.search(query, limit=16, cutoff=40, exclude=(others[0].decision_id,))
            == (others[1:17])
        )
        assert left.lookup(query, (1, 2, record.decision_id), cutoff=40) == tuple(
            n for n in others if n.decision_id in (1, 2)
        )
        paths = left.expand([others[0].decision_id], cutoff=40)
        assert paths and all(path.decision_id != record.decision_id for path in paths)
        assert left.latest_decision_id() == 40


def test_predictions_by_hand(tmp_path: Path) -> None:
    """Three standard attempts that differ in finish and outcome only, and a lone cautious one.

    Equal finishes are 0 apart and weigh 1. Other finishes have d^2 = 2, so at h = 1 they weigh
    exp(-2 / 2) = 0.36788.
    """
    standard, cautious = lift_candidate("standard_0"), lift_candidate("cautious_0")
    attempts = [
        Attempt(lift_context("matte"), standard, make_outcome()),
        Attempt(lift_context("matte"), standard, make_outcome("slip_during_lift")),
        Attempt(lift_context("glossy"), standard, make_outcome()),
        Attempt(lift_context("glossy"), cautious, make_outcome()),
    ]
    w = math.exp(-1)
    actual = predict(tmp_path, attempts, 1.0)
    expected = [
        # Left out 1: record 2 failed (weight 1), record 3 succeeded (weight w).
        Prediction(7, 1, 1.0, "matte", "standard", w / (1 + w), True, 1 + w, 1.0),
        # Left out 2: record 1 succeeded (weight 1), record 3 succeeded.
        Prediction(7, 2, 1.0, "matte", "standard", 1.0, False, 1 + w, 1.0),
        # Left out 3: both others are matte, one of them failed.
        Prediction(7, 3, 1.0, "glossy", "standard", 0.5, True, 2 * w, 0.0),
        # No other cautious attempt: no support, so no knowledge.
        Prediction(7, 4, 1.0, "glossy", "cautious", 0.5, True, 0.0, 0.0),
    ]
    assert [field.name for field in dataclasses.fields(Prediction)] == FIELDS
    for one, other in zip(actual, expected, strict=True):
        for name in FIELDS:
            wanted = getattr(other, name)
            approximate = pytest.approx(wanted, abs=1e-12) if type(wanted) is float else wanted
            assert getattr(one, name) == approximate, (other.decision_id, name)

    # Brier: (e.g. first row) w / (1 + w) = 0.268941, so (0.731059^2 + 1 + 0.25 + 0.25) / 4.
    (result,) = evaluate_grid(actual, (1.0,), 0.0)
    assert result.brier == pytest.approx((0.7310585786300049**2 + 1.5) / 4, abs=1e-12)


@pytest.mark.parametrize("h", [0.25, 1.5])
def test_predictions_match_the_reference_with_later_records_and_the_cap(
    h: float, tmp_path: Path
) -> None:
    attempts = calibration_attempts()
    numbered = dict(enumerate(attempts, start=1))
    predictions = predict(tmp_path, attempts, h)
    assert len(predictions) == 64
    for prediction, (left, attempt) in zip(predictions, numbered.items(), strict=True):
        others = {i: a for i, a in numbered.items() if i != left}
        evidence = reference_evidence(others, attempt.context, attempt.candidate, "vector", h)
        weights = {record.decision_id: record.weight for record in evidence}
        failed = [w for i, w in weights.items() if others[i].outcome.label != "success"]
        finish = attempt.context.categorical["finish"]
        same = [w for i, w in weights.items() if others[i].context.categorical["finish"] == finish]
        assert (prediction.decision_id, prediction.bandwidth) == (left, h)
        assert (prediction.finish, prediction.family) == (finish, attempt.candidate.action_family)
        assert prediction.support == pytest.approx(math.fsum(weights.values()))
        assert prediction.same_finish_support == pytest.approx(math.fsum(same))
        assert prediction.predicted_success == pytest.approx(
            1 - math.fsum(failed) / math.fsum(weights.values())
        )
    if h == 1.5:  # 15 others per family, all close: the cap applies and is shared
        assert max(p.support for p in predictions) == pytest.approx(8.0)
        assert all(p.same_finish_support < p.support for p in predictions)


# --- The rule -------------------------------------------------------------------------------------


def rows_with(
    h: float, supports: list[float], predicted: list[float] | None = None
) -> list[Prediction]:
    """Predictions for successes. `support` is large, because only the same finish may count."""
    values = predicted or [1.0] * len(supports)
    return [
        Prediction(1060, i, h, "matte", "standard", p, True, 8.0, support)
        for i, (support, p) in enumerate(zip(supports, values, strict=True), start=1)
    ]


def test_the_support_median_decides_at_exactly_four() -> None:
    table = [
        *rows_with(0.25, [0.0, 3.0, 5.0, 100.0]),  # median (3 + 5) / 2 = 4, the mean is 27
        *rows_with(0.5, [0.0, 3.0, 4.999, 100.0]),  # median 3.9995
        *rows_with(0.75, [1.0, 4.0, 9.0]),
    ]
    results = evaluate_grid(table, (0.25, 0.5, 0.75), 4.0)
    assert [result.bandwidth for result in results] == [0.25, 0.5, 0.75]
    assert [result.eligible for result in results] == [True, False, True]
    assert [r.median_same_finish_support for r in results] == pytest.approx([4.0, 3.9995, 4.0])


def test_brier_score_by_hand_and_rounding() -> None:
    table = rows_with(0.5, [8.0] * 4, [1.0, 0.5, 0.2, 0.9])
    table[3] = dataclasses.replace(table[3], succeeded=False)
    (result,) = evaluate_grid(table, (0.5,), 4.0)
    # (0 + 0.25 + 0.64 + 0.81) / 4. An ineligible or opposite-finish row still counts.
    assert result.brier == pytest.approx(0.425, abs=1e-15)
    thirds = rows_with(0.5, [8.0] * 3, [0.0, 1.0, 1.0])
    (result,) = evaluate_grid(thirds, (0.5,), 4.0)
    assert result.brier == 0.333333333333  # rounded to 12 decimals


def result(h: float, brier: float, *, eligible: bool = True) -> BandwidthResult:
    return BandwidthResult(h, 5.0 if eligible else 1.0, eligible, brier)


def test_choice_of_the_bandwidth() -> None:
    assert choose_bandwidth([result(0.5, 0.2), result(1.0, 0.1)]) == 1.0
    assert choose_bandwidth([result(0.25, 0.0, eligible=False), result(1.0, 0.3)]) == 1.0
    for order in ([0.5, 0.75, 1.5], [1.5, 0.75, 0.5]):
        assert choose_bandwidth([result(h, 0.1) for h in order]) == 0.5
    assert choose_bandwidth([result(0.25, 0.0, eligible=False)]) is None
    assert choose_bandwidth([]) is None


def test_scores_that_differ_by_rounding_tie() -> None:
    table = [*rows_with(0.75, [8.0], [0.9]), *rows_with(1.0, [8.0], [0.9 + 1e-15])]
    assert choose_bandwidth(evaluate_grid(table, (0.75, 1.0), 4.0)) == 0.75


# --- The command ----------------------------------------------------------------------------------

OUTPUT = Path("artifacts/m6/bandwidth")


def repository(root: Path, **bandwidth_changes: Any) -> Path:
    make_repository(root)
    content = config_content(
        seeds={"bandwidth": [1060, 1061], "final": [1062], "frozen_store": [1063]},
        bandwidth=bandwidth_changes,
    )
    write_config(root / CONFIG, content)
    commit_all(root)
    return root


@pytest.fixture(scope="module")
def selected(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, FakeLift]:
    root = repository(tmp_path_factory.mktemp("selection") / "repo")
    with fake_lift(slippery) as fake, pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        assert bandwidth.main(["--config", str(CONFIG)]) == 0
    return root, fake


@pytest.fixture
def copied(
    selected: tuple[Path, FakeLift], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    root = tmp_path / "copy"
    shutil.copytree(selected[0], root)
    monkeypatch.chdir(root)
    return root


def adopt(root: Path, **changes: Any) -> None:
    """Write the selection into the config, as is done by hand after the run."""
    path = root / OUTPUT / "selection.json"
    chosen = {"value": json.loads(path.read_text())["selected"], "selection_sha256": sha256(path)}
    content = config_content(
        seeds={"bandwidth": [1060, 1061], "final": [1062], "frozen_store": [1063]},
        bandwidth=chosen | changes,
    )
    write_config(root / CONFIG, content)


def test_selection_files(selected: tuple[Path, FakeLift]) -> None:
    root, fake = selected
    assert fake.details("make_env") == [1060, 1061]  # each seed is simulated once
    assert fake.count("reset") == 128
    table = read_csv(root / OUTPUT / "predictions.csv")
    assert list(table[0]) == FIELDS
    assert len(table) == 2 * 64 * 5
    keys = {(row["seed"], row["bandwidth"], row["decision_id"]) for row in table}
    assert len(keys) == len(table)
    assert {row["seed"] for row in table} == {"1060", "1061"}
    selection = json.loads((root / OUTPUT / "selection.json").read_text())
    assert set(selection) == set(
        "schema_version command commit versions source_sha256 seeds grid min_median_support "
        "predictions_sha256 results selected".split()
    )
    assert (selection["seeds"], selection["grid"]) == ([1060, 1061], list(GRID))
    assert selection["min_median_support"] == 4.0
    assert selection["predictions_sha256"] == sha256(root / OUTPUT / "predictions.csv")
    assert sorted(p.name for p in (root / OUTPUT).glob("*.sqlite")) == [
        "seed-1060.sqlite",
        "seed-1061.sqlite",
    ]

    # Medians, scores and the choice, again from the exported rows alone.
    eligible = {}
    for h, stored_result in zip(GRID, selection["results"], strict=True):
        mine = [row for row in table if float(row["bandwidth"]) == h]
        assert len(mine) == 128
        median = percentile([float(row["same_finish_support"]) for row in mine], 0.5)
        errors = [(float(r["predicted_success"]) - int(r["succeeded"])) ** 2 for r in mine]
        brier = math.fsum(errors) / 128
        assert stored_result["median_same_finish_support"] == pytest.approx(median)
        assert stored_result["brier"] == pytest.approx(brier, abs=1e-12)
        assert stored_result["eligible"] == (median >= 4.0)
        if median >= 4.0:
            eligible[h] = round(brier, 12)
    assert selection["selected"] == min(eligible, key=lambda h: (eligible[h], h))


def test_a_selection_is_made_once(copied: Path) -> None:
    before = {p.name: sha256(p) for p in (copied / OUTPUT).iterdir() if p.is_file()}
    assert bandwidth.main(["--config", str(CONFIG)]) == 3
    assert {p.name: sha256(p) for p in (copied / OUTPUT).iterdir() if p.is_file()} == before


def test_verify_accepts_the_selection_and_detects_changes(copied: Path) -> None:
    command = ["--config", str(CONFIG), "--verify"]
    adopt(copied)
    assert bandwidth.main(command) == 0

    selection = json.loads((copied / OUTPUT / "selection.json").read_text())
    other = next(h for h in GRID if h != selection["selected"])
    adopt(copied, value=other)
    assert bandwidth.main(command) == 1
    adopt(copied, selection_sha256="0" * 64)
    assert bandwidth.main(command) == 1


@pytest.mark.parametrize("rehashed", [False, True])
def test_verify_detects_a_changed_prediction(rehashed: bool, copied: Path) -> None:
    path = copied / OUTPUT / "predictions.csv"
    table = read_csv(path)
    # 0.5 away from the outcome instead of nearly 0, in one row of 640.
    table[7] |= {"predicted_success": "0.5"}
    write_csv(path, FIELDS, table)
    if rehashed:  # even with a matching hash, the results no longer follow from the rows
        selection_path = copied / OUTPUT / "selection.json"
        selection = json.loads(selection_path.read_text())
        selection["predictions_sha256"] = sha256(path)
        selection_path.write_text(json.dumps(selection, indent=1) + "\n")
    adopt(copied)
    assert bandwidth.main(["--config", str(CONFIG), "--verify"]) == 1


def rejudged(root: Path, change: Callable[[dict[str, str]], dict[str, str] | None]) -> None:
    """Change predictions.csv, and make everything that is derived from it agree."""
    path = root / OUTPUT / "predictions.csv"
    table = [new for row in read_csv(path) if (new := change(row))]
    write_csv(path, FIELDS, table)
    predictions = [
        Prediction(
            int(row["seed"]),
            int(row["decision_id"]),
            float(row["bandwidth"]),
            row["finish"],
            row["family"],
            float(row["predicted_success"]),
            row["succeeded"] == "1",
            float(row["support"]),
            float(row["same_finish_support"]),
        )
        for row in table
    ]
    results = evaluate_grid(predictions, GRID, 4.0)
    file = root / OUTPUT / "selection.json"
    selection = json.loads(file.read_text()) | {
        "predictions_sha256": sha256(path),
        "results": [dataclasses.asdict(result) for result in results],
        "selected": choose_bandwidth(results),
    }
    file.write_text(json.dumps(selection, indent=1) + "\n")
    adopt(root)


def last_of_1060(row: dict[str, str]) -> bool:
    return (row["seed"], row["decision_id"]) == ("1060", "64")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        pytest.param(lambda row: row, 0, id="64 and 64"),
        pytest.param(lambda row: None if last_of_1060(row) else row, 1, id="63 and 64"),
        # The total is right, but not the count of each seed.
        pytest.param(
            lambda row: row | {"seed": "1061", "decision_id": "65"} if last_of_1060(row) else row,
            1,
            id="63 and 65",
        ),
    ],
)
def test_each_seed_needs_exactly_64_records(
    change: Callable[[dict[str, str]], dict[str, str] | None], code: int, copied: Path
) -> None:
    rejudged(copied, change)
    assert bandwidth.main(["--config", str(CONFIG), "--verify"]) == code


def test_a_short_calibration_selects_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = repository(tmp_path / "repo")
    monkeypatch.chdir(root)
    simulate = bandwidth.simulate_calibration
    monkeypatch.setattr(
        bandwidth, "simulate_calibration", lambda *args, **kwargs: simulate(*args, **kwargs)[:-1]
    )
    with fake_lift(slippery):
        try:
            code = bandwidth.main(["--config", str(CONFIG)])
        except Exception as error:  # any refusal will do, but not a selection
            code = repr(error)
    assert code != 0
    assert not (root / OUTPUT / "selection.json").exists()


def test_no_eligible_bandwidth_stops_with_exit_4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = repository(tmp_path / "repo", min_median_support=7.5)  # 7 others share the finish
    monkeypatch.chdir(root)
    with fake_lift(slippery):
        assert bandwidth.main(["--config", str(CONFIG)]) == 4
    selection = json.loads((root / OUTPUT / "selection.json").read_text())
    assert selection["selected"] is None
    assert [r["eligible"] for r in selection["results"]] == [False] * 5
    assert len(read_csv(root / OUTPUT / "predictions.csv")) == 640
    assert np.isfinite([r["brier"] for r in selection["results"]]).all()
