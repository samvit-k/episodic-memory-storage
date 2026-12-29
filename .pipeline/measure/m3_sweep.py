"""Checklist 3.4: the declared M3 sweep and its selection.

    m3_sweep.py --config configs/m3_sweep.toml            run once, or resume after a crash
    m3_sweep.py --config configs/m3_sweep.toml --verify   recompute the results from sweep.csv

Exit codes: 0 a combo was selected, 1 none qualifies or --verify found a difference, 3 refused.
"""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import m3_common as common
from m3_common import ARTIFACTS, ROOT, RefusedError, Sweep

CSV: Final = ARTIFACTS / "sweep.csv"
META: Final = ARTIFACTS / "sweep_meta.json"
SUMMARY: Final = ARTIFACTS / "sweep_summary.json"
REGIMES: Final = ARTIFACTS / "regimes.toml"


def results(sweep: Sweep, meta: dict[str, Any]) -> tuple[str, str | None]:
    """Text of sweep_summary.json, and of regimes.toml if a combo qualifies."""
    rows = common.load_rows(CSV, sweep.trials())
    combos = common.sweep_combos(sweep, rows)
    chosen = common.select(combos)
    csv_sha256 = common.sha256(CSV)
    entries = []
    for combo in combos:
        margin = common.slack(combo)
        entries.append(
            {
                **asdict(combo),
                "slip_share": float(common.slip_share(combo.glossy_standard)),
                "slack": None if margin is None else str(margin),
                "qualifies": common.qualifies(combo),
                "selected": combo == chosen,
            }
        )
    summary = {
        "schema_version": 1,
        "command": meta["command"],
        "commit": meta["commit"],
        "config_sha256": sweep.sha256,
        "csv_sha256": csv_sha256,
        "trials": len(rows),
        **common.timing(rows),
        "combos": entries,
    }
    regimes = common.regimes_text(sweep, csv_sha256, chosen) if chosen else None
    return common.json_text(summary), regimes


def run(sweep: Sweep) -> int:
    common.require_not_run(SUMMARY)
    common.require_clean_sources()
    common.require_committed_and_frozen(ROOT, sweep.path)
    meta = {
        "schema_version": 1,
        "command": f"uv run python .pipeline/measure/m3_sweep.py --config {sweep.path}",
        **common.run_identity(__file__),
        "config": sweep.path,
        "config_sha256": sweep.sha256,
    }
    with common.exclusive(ROOT / sweep.path):
        common.require_not_run(SUMMARY)  # another process may have finished before the lock
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        common.run_trials(sweep.trials(), common.TrialLog(CSV, META, meta, common.TRIAL_FIELDS))
        summary, regimes = results(sweep, meta)
        # The summary marks the sweep as finished, so it comes last.
        if regimes is not None:
            common.write_text(REGIMES, regimes)
        common.write_text(SUMMARY, summary)
    return report(regimes)


def verify(sweep: Sweep) -> int:
    meta = common.load_json(META)
    if meta["config_sha256"] != sweep.sha256:
        raise RefusedError(f"{sweep.path} is not the config that the sweep used")
    summary, regimes = results(sweep, meta)
    expected = {SUMMARY: summary}
    frozen = ROOT / common.REGIMES
    if regimes is not None:
        expected[REGIMES] = regimes
        if frozen.exists():
            expected[frozen] = regimes
    problems = common.disagreements(expected)
    if regimes is None:
        problems += [f"{p} exists but nothing qualifies" for p in (REGIMES, frozen) if p.exists()]
    for problem in problems:
        print(f"MISMATCH {problem}")
    status = report(regimes)
    return common.EXIT_FAILED if problems else status


def report(regimes: str | None) -> int:
    if regimes is None:
        print(f"FAIL no combo meets every threshold; see {SUMMARY}")
        return common.EXIT_FAILED
    print(regimes, end="")
    print(f"selected one combo; see {SUMMARY}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or verify the declared M3 sweep.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="recompute without simulating")
    arguments = parser.parse_args()
    try:
        path = arguments.config.resolve()
        if not path.is_relative_to(ROOT):
            raise RefusedError(f"{path} is outside the repository")
        sweep = common.load_sweep(path.relative_to(ROOT).as_posix())
        return verify(sweep) if arguments.verify else run(sweep)
    except RefusedError as error:
        print(f"REFUSED {error}", file=sys.stderr)
        return common.EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
