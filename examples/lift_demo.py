"""Run the Lift simulator with and without episodic memory, and print every online attempt.

One tuning seed, not evidence. The evaluation is in artifacts/m6/report.md.
"""

import argparse
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, get_args

from episodic_memory import EpisodicMemoryError, MemoryConfig, ValidationError
from episodic_memory.adapters.lift.regimes import LiftSetup, load_lift_setup, read_toml
from episodic_memory.adapters.lift.runner import (
    make_run_config,
    run_condition,
    simulate_calibration,
)
from episodic_memory.core.config import Variant
from episodic_memory.core.types import checked_int, checked_text, finite_number
from episodic_memory.storage.sqlite_store import check_store

_SCHEMA_VERSION: Final = 1
_TUNING_SEEDS: Final = range(1000, 1100)  # the evaluation's other seeds stay unused
_WITHOUT_MEMORY: Final = ("base", "finish_rule")
_ONLINE_ATTEMPTS: Final = """
SELECT d.decision_id, d.finish, d.candidate_id, d.selector_source, d.outcome,
       a.base_candidate_id, a.support, a.margin, a.retrieved_decision_ids_json,
       a.expanded_decision_ids_json, a.candidate_scores_json
FROM decisions d JOIN audit_entries a USING (decision_id)
WHERE d.phase = 'online' ORDER BY d.decision_id
"""


@dataclass(frozen=True, slots=True)
class DemoSettings:
    """The checked content of the config. Paths are relative to the working directory."""

    experiment_id: str
    regimes: Path
    output: Path
    seed: int
    attempts_per_block: int
    variants: tuple[Variant, ...]
    bandwidth: float


def load_demo(path: Path) -> DemoSettings:
    """Read and check the demo config.

    Raises:
        OSError: if the file cannot be read.
        ValidationError: if it is not TOML, or a key or value is invalid.
    """
    declared, _ = read_toml(path)
    expected = {field.name for field in fields(DemoSettings)} | {"schema_version"}
    if declared.keys() != expected:
        missing, unknown = sorted(expected - declared.keys()), sorted(declared.keys() - expected)
        raise ValidationError(f"{path}: missing keys {missing}, unknown keys {unknown}")
    version, variants = declared["schema_version"], declared["variants"]
    if type(version) is not int or version != _SCHEMA_VERSION:
        raise ValidationError(f"{path}: schema_version must be {_SCHEMA_VERSION}, got {version!r}")
    if not isinstance(variants, list) or not variants:
        raise ValidationError(f"{path}: variants must be a non-empty list, got {variants!r}")
    if any(variant not in get_args(Variant) for variant in variants):
        raise ValidationError(f"{path}: variants must be from {get_args(Variant)}, got {variants}")
    if len(set(variants)) != len(variants):
        raise ValidationError(f"{path}: variants must be unique, got {variants}")
    seed = checked_int("seed", declared["seed"])
    if seed not in _TUNING_SEEDS:
        raise ValidationError(f"{path}: seed must be a tuning seed, 1000 to 1099, got {seed}")
    bandwidth = finite_number("bandwidth", declared["bandwidth"])
    if bandwidth <= 0:
        raise ValidationError(f"{path}: bandwidth must be positive, got {bandwidth}")
    return DemoSettings(
        experiment_id=checked_text("experiment_id", declared["experiment_id"]),
        regimes=Path(checked_text("regimes", declared["regimes"])),
        output=Path(checked_text("output", declared["output"])),
        seed=seed,
        attempts_per_block=checked_int(
            "attempts_per_block", declared["attempts_per_block"], least=1
        ),
        variants=tuple(variants),
        bandwidth=bandwidth,
    )


def run_demo(settings: DemoSettings) -> Path:
    """Run every variant on the same attempts and return the new run directory.

    Raises:
        OSError: if the regimes file cannot be read or the directory cannot be made.
        EpisodicMemoryError: if the regimes file is invalid or a store fails.
    """
    setup = load_lift_setup(settings.regimes)
    configs = _run_configs(settings, setup)
    directory = settings.output / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    directory.mkdir(parents=True)
    print(f"seed {settings.seed}: simulating the calibration that every variant shares", flush=True)
    calibration = simulate_calibration(settings.seed, setup)
    for variant, config in configs.items():
        print(f"{variant}: replaying the calibration, then running online", flush=True)
        run_condition(
            directory / f"{variant}.sqlite",
            config,
            setup,
            calibration,
            attempts_per_block=settings.attempts_per_block,
        )
    return directory


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Lift demo.")
    parser.add_argument("--config", type=Path, required=True)
    options = parser.parse_args(arguments)
    try:
        settings = load_demo(options.config)
        return 0 if _report(settings, run_demo(settings)) else 1
    except (OSError, EpisodicMemoryError) as error:
        print(f"demo failed: {error}", file=sys.stderr)
        return 1


def _run_configs(settings: DemoSettings, setup: LiftSetup) -> dict[Variant, MemoryConfig]:
    return {
        variant: make_run_config(
            variant,
            settings.seed,
            setup,
            experiment_id=settings.experiment_id,
            bandwidth=None if variant in _WITHOUT_MEMORY else settings.bandwidth,
            attempts_per_block=settings.attempts_per_block,
        )
        for variant in settings.variants
    }


def _report(settings: DemoSettings, directory: Path) -> bool:
    """Print the run from its databases. False if a store contradicts itself."""
    databases = {variant: directory / f"{variant}.sqlite" for variant in settings.variants}
    attempts = {variant: _online_attempts(path) for variant, path in databases.items()}

    print("\nOnline attempts: candidate, what chose it, outcome")
    print("  #  finish  " + "".join(f"{variant:<42}" for variant in attempts).rstrip())
    for index, same in enumerate(zip(*attempts.values(), strict=True), start=1):
        cells = (f"{r['candidate_id']}, {r['selector_source']}, {r['outcome']}" for r in same)
        line = f"{index:>3}  {same[0]['finish']:<8}" + "".join(f"{cell:<42}" for cell in cells)
        print(line.rstrip())

    print("\nSuccesses")
    for variant, rows in attempts.items():
        print(f"  {variant}: {_successes(rows, 'glossy')}, {_successes(rows, 'matte')}")

    print(f"\n{_explain_override(attempts)}")

    print("\nStore check")
    configs = _run_configs(settings, load_lift_setup(settings.regimes))
    consistent = True
    for variant, path in databases.items():
        issues = check_store(path, configs[variant])
        consistent = consistent and not issues
        print(f"  {path}: {len(issues)} issues")
        for issue in issues:
            print(f"    {issue.kind}, decision {issue.decision_id}: {issue.detail}")

    print("\nThis is one tuning seed, not evidence.")
    return consistent


def _online_attempts(path: Path) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        return connection.execute(_ONLINE_ATTEMPTS).fetchall()


def _successes(rows: Sequence[sqlite3.Row], finish: str) -> str:
    outcomes = [row["outcome"] for row in rows if row["finish"] == finish]
    return f"{finish} {outcomes.count('success')} of {len(outcomes)}"


def _explain_override(attempts: Mapping[Variant, Sequence[sqlite3.Row]]) -> str:
    """The first override, from its audit entry."""
    for variant, rows in attempts.items():
        for index, row in enumerate(rows, start=1):
            if row["selector_source"] != "memory":
                continue
            base, chosen = row["base_candidate_id"], row["candidate_id"]
            ranked = json.loads(row["candidate_scores_json"])["candidates"]
            scores = {entry["candidate_id"]: entry["final_score"] for entry in ranked}
            retrieved = json.loads(row["retrieved_decision_ids_json"])[chosen]
            expanded = json.loads(row["expanded_decision_ids_json"])[chosen]
            return (
                f"First override: {variant}, attempt {index}, decision {row['decision_id']}\n"
                f"  base choice {base}: score {scores[base]:.3f}\n"
                f"  memory choice {chosen}: score {scores[chosen]:.3f}\n"
                f"  support {row['support']:.2f}, margin {row['margin']:.3f}\n"
                f"  evidence for {chosen}: retrieved decisions {retrieved}, "
                f"added by expansion {expanded}"
            )
    return "Memory made no override in this run."


if __name__ == "__main__":
    raise SystemExit(main())
