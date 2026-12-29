"""Checklist 3.5: the held-out candidate-contrast gate, Decision 7.

    m3_gate.py            run once, or resume after a crash
    m3_gate.py --verify   recompute gate.json from gate_trials.csv

Exit codes: 0 every criterion passed, 1 a criterion was missed or --verify found a difference,
3 refused.
"""

import argparse
import sys
import tomllib
from collections import Counter
from fractions import Fraction
from typing import Any, Final

import m3_common as common
from m3_common import ARTIFACTS, CAUTIOUS, ROOT, STANDARD, THRESHOLDS, RefusedError, Trial

from episodic_memory.policies.scripted_grasp import GraspSetting

COMMAND: Final = "uv run python .pipeline/measure/m3_gate.py"
SWEEP_CONFIG: Final = "configs/m3_sweep.toml"
SEEDS: Final = range(2000, 2100)
CELLS: Final = {
    "matte_standard": ("matte", STANDARD),
    "matte_cautious": ("matte", CAUTIOUS),
    "glossy_standard": ("glossy", STANDARD),
    "glossy_cautious": ("glossy", CAUTIOUS),
}

SWEEP_CSV: Final = ARTIFACTS / "sweep.csv"
SWEEP_META: Final = ARTIFACTS / "sweep_meta.json"
CSV: Final = ARTIFACTS / "gate_trials.csv"
META: Final = ARTIFACTS / "gate_meta.json"
REPORT: Final = ARTIFACTS / "gate.json"


def gate_trials() -> list[Trial]:
    """The 400 trials in the frozen regimes.

    Raises:
        RefusedError: if configs/regimes.toml is not what the rule selects from sweep.csv.
    """
    sweep = common.load_sweep(SWEEP_CONFIG)
    rows = common.load_rows(SWEEP_CSV, sweep.trials())
    chosen = common.select(common.sweep_combos(sweep, rows))
    if chosen is None:
        raise RefusedError("nothing qualifies in sweep.csv")
    expected = common.regimes_text(sweep, common.sha256(SWEEP_CSV), chosen)
    problems = common.disagreements({ROOT / common.REGIMES: expected})
    if problems:
        raise RefusedError(problems[0])
    regimes = tomllib.loads(expected)
    glossy, setting = regimes["glossy"], GraspSetting(**regimes["grasp"])
    return [
        common.matte_trial(seed, setting, candidate_id)
        if finish == "matte"
        else Trial(seed, glossy["mass_kg"], glossy["sliding_friction"], setting, candidate_id)
        for seed in SEEDS
        for finish, candidate_id in CELLS.values()
    ]


def build_report(meta: dict[str, Any], trials: list[Trial]) -> dict[str, Any]:
    """Everything in gate.json, from the metadata and gate_trials.csv."""
    rows = common.load_rows(CSV, trials)
    by_cell = {
        name: [r for r in rows if (r["finish"], r["candidate_id"]) == cell]
        for name, cell in CELLS.items()
    }
    cells = {name: common.summarise(cell_rows) for name, cell_rows in by_cell.items()}
    rates = {name: common.success_rate(cell) for name, cell in cells.items()}
    slips = common.slip_share(cells["glossy_standard"])
    standard, cautious = cells["matte_standard"], cells["matte_cautious"]

    def criterion(name: str, value: Fraction, comparison: str) -> dict[str, Any]:
        limit = THRESHOLDS[name]
        met = {">=": value >= limit, "<=": value <= limit, ">": value > limit}[comparison]
        return {
            "name": name,
            "value": float(value),
            "comparison": comparison,
            "threshold": float(limit),
            "passed": met,
        }

    criteria = [
        criterion("matte_standard_success_min", rates["matte_standard"], ">="),
        criterion("glossy_standard_success_max", rates["glossy_standard"], "<="),
        criterion("glossy_standard_slip_share_above", slips, ">"),
        criterion("glossy_cautious_success_min", rates["glossy_cautious"], ">="),
        criterion("matte_cautious_success_min", rates["matte_cautious"], ">="),
        {
            "name": "matte_cautious_slower_or_lower_return",
            "value": {
                "extra_steps": cautious.mean_steps - standard.mean_steps,
                "extra_return": cautious.mean_return - standard.mean_return,
            },
            "comparison": "extra_steps > threshold or extra_return < threshold",
            "threshold": 0.0,
            "passed": common.slower_or_lower_return(cautious, standard),
        },
    ]
    return {
        **{key: meta[key] for key in ("schema_version", "command", "commit", "versions")},
        "source_sha256": meta["source_sha256"],
        "regimes_sha256": meta["regimes_sha256"],
        "trials_sha256": common.sha256(CSV),
        "cells": {
            name: {
                "n": cell.n,
                "successes": cell.successes,
                "labels": dict(sorted(Counter(r["label"] for r in by_cell[name]).items())),
                "success_rate": float(rates[name]),
                "wilson95": list(common.wilson95(cell.successes, cell.n)),
                "mean_steps": cell.mean_steps,
                "mean_return": cell.mean_return,
            }
            for name, cell in cells.items()
        },
        "slip_share": float(slips),
        "criteria": criteria,
        **common.timing(rows),
        "passed": all(entry["passed"] for entry in criteria),
    }


def run() -> int:
    common.require_not_run(REPORT)
    common.require_clean_sources()
    for path in (SWEEP_CONFIG, common.REGIMES):
        common.require_committed_and_frozen(ROOT, path)
    trials = gate_trials()
    identity = common.run_identity(__file__)
    _require_same_as_sweep(identity)
    meta = {
        "schema_version": 1,
        "command": COMMAND,
        **identity,
        "regimes_sha256": common.sha256(ROOT / common.REGIMES),
        "sweep_csv_sha256": common.sha256(SWEEP_CSV),
    }
    with common.exclusive(ROOT / common.REGIMES):
        common.require_not_run(REPORT)  # another process may have finished before the lock
        common.run_trials(trials, common.TrialLog(CSV, META, meta, common.TRIAL_FIELDS))
        report = build_report(meta, trials)
        common.write_text(REPORT, common.json_text(report))
    return print_report(report)


def _require_same_as_sweep(identity: dict[str, Any]) -> None:
    """Raise RefusedError if the sweep ran with other packages or other source files."""
    sweep = common.load_json(SWEEP_META)
    if sweep["versions"] != identity["versions"]:
        raise RefusedError(f"the sweep used {sweep['versions']}, this is {identity['versions']}")
    for name, digest in sweep["source_sha256"].items():
        if common.sha256(ROOT / name) != digest:
            raise RefusedError(f"{name} changed after the sweep")


def verify() -> int:
    meta = common.load_json(META)
    trials = gate_trials()
    recorded = {"regimes_sha256": ROOT / common.REGIMES, "sweep_csv_sha256": SWEEP_CSV}
    problems = [
        f"{path} is not the file that the gate used"
        for name, path in recorded.items()
        if meta[name] != common.sha256(path)
    ]
    report = build_report(meta, trials)
    problems += common.disagreements({REPORT: common.json_text(report)})
    for problem in problems:
        print(f"MISMATCH {problem}")
    status = print_report(report)
    return common.EXIT_FAILED if problems else status


def print_report(report: dict[str, Any]) -> int:
    for name, cell in report["cells"].items():
        low, high = cell["wilson95"]
        print(
            f"{name}: {cell['successes']}/{cell['n']}, wilson95 [{low:.3f}, {high:.3f}], "
            f"labels {cell['labels']}"
        )
    for entry in report["criteria"]:
        verdict = "PASS" if entry["passed"] else "MISSED"
        print(
            f"{verdict} {entry['name']}: {entry['value']} "
            f"({entry['comparison']}, threshold {entry['threshold']})"
        )
    print(f"{report['steps_per_second']:.0f} control steps per second")
    print(f"{'PASS' if report['passed'] else 'FAIL'} {REPORT}")
    return 0 if report["passed"] else common.EXIT_FAILED


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or verify the held-out M3 gate.")
    parser.add_argument("--verify", action="store_true", help="recompute without simulating")
    arguments = parser.parse_args()
    try:
        return verify() if arguments.verify else run()
    except RefusedError as error:
        print(f"REFUSED {error}", file=sys.stderr)
        return common.EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
