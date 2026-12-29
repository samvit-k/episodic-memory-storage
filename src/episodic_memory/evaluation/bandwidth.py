"""Selects the similarity bandwidth on the tuning seeds, by leave-one-out prediction.

    bandwidth --config FILE            simulate, predict and select, once
    bandwidth --config FILE --verify   recompute the selection from predictions.csv

Exit codes: 0 passed, 1 --verify found a difference, 3 refused, 4 no bandwidth is eligible.
"""

import argparse
import math
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Final

from episodic_memory.adapters.lift.memory_schema import to_core_candidates
from episodic_memory.adapters.lift.regimes import LiftSetup, load_lift_setup
from episodic_memory.adapters.lift.runner import (
    make_run_config,
    replay_calibration,
    simulate_calibration,
)
from episodic_memory.core.config import MemoryConfig
from episodic_memory.core.critic import score_candidate
from episodic_memory.core.encoder import FeatureEncoder
from episodic_memory.core.errors import ValidationError
from episodic_memory.core.evidence import build_evidence
from episodic_memory.core.interfaces import EvidenceStore
from episodic_memory.core.memory import EpisodicMemory
from episodic_memory.core.types import Candidate, Context
from episodic_memory.evaluation.evidence_sources import LeaveOneOut
from episodic_memory.evaluation.export import (
    SCHEMA_VERSION,
    csv_bytes,
    file_sha256,
    json_bytes,
    read_rows,
)
from episodic_memory.evaluation.runner import (
    EXIT_FAILED,
    EXIT_REFUSED,
    SELECTION,
    RefusedError,
    command_line,
    current_commit,
    read_json,
    software_versions,
    source_sha256,
)
from episodic_memory.evaluation.settings import EvalSettings, load_settings
from episodic_memory.policies.scripted_grasp import propose
from episodic_memory.storage.sqlite_store import SqliteStore, check_store

EXIT_NOT_ELIGIBLE: Final = 4

_EXPERIMENT: Final = "m6-bandwidth"
_PREDICTIONS: Final = SELECTION.with_name("predictions.csv")
_RECORDS_PER_SEED: Final = 64
_BRIER_DECIMALS: Final = 12  # rounding error must not break a tie


@dataclass(frozen=True, slots=True)
class Prediction:
    """One left-out record predicted at one bandwidth."""

    seed: int
    decision_id: int
    bandwidth: float
    finish: str
    family: str
    predicted_success: float
    succeeded: bool
    support: float
    same_finish_support: float


@dataclass(frozen=True, slots=True)
class BandwidthResult:
    """How one bandwidth did over all left-out records."""

    bandwidth: float
    median_same_finish_support: float
    eligible: bool
    brier: float


@dataclass(frozen=True, slots=True)
class LeftOut:
    """One stored decision."""

    decision_id: int
    context: Context
    candidate: Candidate
    succeeded: bool


def predict_left_out(
    store: EvidenceStore, config: MemoryConfig, records: Sequence[LeftOut], bandwidth: float
) -> tuple[Prediction, ...]:
    """Predict each record from vector evidence over every other record of the store.

    Later records count too, because this tunes a parameter and is not a run.
    """
    config = replace(config, variant="vector", bandwidth=bandwidth)
    encoder = FeatureEncoder(config.feature_schema)
    cutoff = store.latest_decision_id()
    predictions = []
    for record in records:
        others = LeaveOneOut(store, record.decision_id)
        query = encoder.encode(record.context, record.candidate)
        evidence = build_evidence(
            query,
            record.context,
            record.candidate,
            cutoff=cutoff,
            vectors=others,
            graph=others,
            config=config,
        )
        scored = score_candidate(record.candidate, evidence, config)
        finish = record.context.categorical["finish"]
        same_finish = {
            neighbor.decision_id
            for neighbor in others.search(
                query, limit=cutoff, cutoff=cutoff, match={"finish": finish}
            )
        }
        predictions.append(
            Prediction(
                seed=config.seed,
                decision_id=record.decision_id,
                bandwidth=bandwidth,
                finish=finish,
                family=record.candidate.action_family,
                predicted_success=1.0 - scored.failure_risk if scored.support > 0 else 0.5,
                succeeded=record.succeeded,
                support=scored.support,
                same_finish_support=math.fsum(
                    r.weight for r in evidence.records if r.decision_id in same_finish
                ),
            )
        )
    return tuple(predictions)


def evaluate_grid(
    predictions: Sequence[Prediction], grid: Sequence[float], min_median_support: float
) -> tuple[BandwidthResult, ...]:
    """Judge every bandwidth of the grid.

    Raises:
        ValidationError: if a bandwidth has no predictions.
    """
    results = []
    for bandwidth in grid:
        own = [p for p in predictions if p.bandwidth == bandwidth]
        if not own:
            raise ValidationError(f"there are no predictions for bandwidth {bandwidth}")
        median = float(statistics.median(p.same_finish_support for p in own))
        error = math.fsum((p.predicted_success - p.succeeded) ** 2 for p in own) / len(own)
        results.append(
            BandwidthResult(
                bandwidth=bandwidth,
                median_same_finish_support=median,
                eligible=median >= min_median_support,
                brier=round(error, _BRIER_DECIMALS),
            )
        )
    return tuple(results)


def choose_bandwidth(results: Sequence[BandwidthResult]) -> float | None:
    """The eligible bandwidth with the lowest Brier score, the smaller one on a tie."""
    eligible = [result for result in results if result.eligible]
    if not eligible:
        return None
    return min(eligible, key=lambda result: (result.brier, result.bandwidth)).bandwidth


def _select(settings: EvalSettings, setup: LiftSetup) -> int:
    root, directory = Path.cwd(), SELECTION.parent
    if SELECTION.exists():
        raise RefusedError(f"{SELECTION} exists; the bandwidth is selected once")
    if directory.exists() and any(directory.iterdir()):
        raise RefusedError(f"{directory} holds an unfinished selection; move it away first")
    provenance: dict[str, Any] = {
        "command": command_line("bandwidth"),
        "commit": current_commit(root),
        "versions": software_versions(),
        "source_sha256": source_sha256(root),
    }
    directory.mkdir(parents=True, exist_ok=True)
    predictions: list[Prediction] = []
    for seed in settings.bandwidth_seeds:
        started = time.perf_counter()
        path = directory / f"seed-{seed}.sqlite"
        predictions += _predict_seed(path, seed, settings.bandwidth_grid, setup)
        print(f"seed {seed}: {time.perf_counter() - started:.1f} s", flush=True)

    _PREDICTIONS.write_bytes(csv_bytes(Prediction, predictions))
    results = evaluate_grid(predictions, settings.bandwidth_grid, settings.min_median_support)
    selected = choose_bandwidth(results)
    SELECTION.write_bytes(
        json_bytes(
            {
                "schema_version": SCHEMA_VERSION,
                **provenance,
                "seeds": list(settings.bandwidth_seeds),
                "grid": list(settings.bandwidth_grid),
                "min_median_support": settings.min_median_support,
                "predictions_sha256": file_sha256(_PREDICTIONS),
                "results": [asdict(result) for result in results],
                "selected": selected,
            }
        )
    )
    for result in results:
        print(result)
    if selected is None:
        print("no bandwidth is eligible; stop and ask, do not change the grid or the rule")
        return EXIT_NOT_ELIGIBLE
    print(f"Add to [bandwidth] in {settings.path}:")
    print(f'value = {selected}\nselection_sha256 = "{file_sha256(SELECTION)}"')
    return 0


def _predict_seed(
    path: Path, seed: int, grid: Iterable[float], setup: LiftSetup
) -> list[Prediction]:
    """Calibrate one seed into its own database, and predict each record at every bandwidth."""
    calibration = simulate_calibration(seed, setup)
    if len(calibration) != _RECORDS_PER_SEED:
        raise RuntimeError(f"seed {seed} has {len(calibration)} of {_RECORDS_PER_SEED} records")
    grasps = propose(setup.grasp)
    config = make_run_config("base", seed, setup, experiment_id=_EXPERIMENT, bandwidth=None)
    store = SqliteStore(path, config)
    try:
        replay_calibration(EpisodicMemory(store, config), calibration, grasps)
        store.finish_run()
        candidates = {c.candidate_id: c for c in to_core_candidates(grasps)}
        # A new file numbers its decisions from 1.
        records = [
            LeftOut(
                decision_id=decision_id,
                context=attempt.context,
                candidate=candidates[attempt.candidate_id],
                succeeded=attempt.result.label == "success",
            )
            for decision_id, attempt in enumerate(calibration, start=1)
        ]
        predictions = [
            prediction
            for bandwidth in grid
            for prediction in predict_left_out(store, config, records, bandwidth)
        ]
    finally:
        store.close()
    issues = check_store(path, config)
    if issues:
        raise RuntimeError(f"{path} is inconsistent: {issues[0]}")
    return predictions


def _verify(settings: EvalSettings) -> list[str]:
    """Every way in which the selection contradicts its predictions or the config."""
    recorded = read_json(SELECTION)
    predictions = read_rows(_PREDICTIONS, Prediction)
    results = evaluate_grid(predictions, settings.bandwidth_grid, settings.min_median_support)
    keys = {(p.seed, p.decision_id, p.bandwidth) for p in predictions}
    per_bandwidth = {
        bandwidth: {(seed, i) for seed, i, h in keys if h == bandwidth}
        for bandwidth in settings.bandwidth_grid
    }
    expected: dict[str, object] = {
        "seeds": list(settings.bandwidth_seeds),
        "grid": list(settings.bandwidth_grid),
        "min_median_support": settings.min_median_support,
        "predictions_sha256": file_sha256(_PREDICTIONS),
        "results": [asdict(result) for result in results],
        "selected": choose_bandwidth(results),
    }
    problems = [
        f"selection.json has another {name}"
        for name, value in expected.items()
        if recorded.get(name) != value
    ]
    if len(keys) != len(predictions) or len(set(map(frozenset, per_bandwidth.values()))) != 1:
        problems.append("predictions.csv does not predict the same records at every bandwidth")
    if {p.seed for p in predictions} != set(settings.bandwidth_seeds):
        problems.append("predictions.csv does not hold exactly the bandwidth seeds")
    counts = Counter(seed for seed, _ in {(p.seed, p.decision_id) for p in predictions})
    problems += [
        f"predictions.csv holds {counts[seed]} records of seed {seed}, not {_RECORDS_PER_SEED}"
        for seed in settings.bandwidth_seeds
        if counts[seed] != _RECORDS_PER_SEED
    ]
    if {p.bandwidth for p in predictions} != set(settings.bandwidth_grid):
        problems.append("predictions.csv does not hold exactly the bandwidth grid")
    if settings.bandwidth != recorded.get("selected"):
        problems.append(f"the config has bandwidth {settings.bandwidth}")
    if settings.bandwidth is not None and settings.selection_sha256 != file_sha256(SELECTION):
        problems.append("the config has another selection_sha256")
    return problems


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="episodic_memory.evaluation.bandwidth")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args(arguments)
    try:
        try:
            settings = load_settings(options.config)
            setup = load_lift_setup(settings.regimes)
        except (OSError, ValidationError) as error:
            raise RefusedError(str(error)) from error
        if not options.verify:
            return _select(settings, setup)
        problems = _verify(settings)
    except RefusedError as error:
        print(f"refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    except (OSError, ValidationError) as error:
        problems = [str(error)]
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    if not problems:
        print("verified: the selection follows from predictions.csv and matches the config")
    return EXIT_FAILED if problems else 0


if __name__ == "__main__":
    sys.exit(main())
