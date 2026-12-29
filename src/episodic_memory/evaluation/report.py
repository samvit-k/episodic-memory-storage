"""Builds summary.json, summary.csv and report.md from the exports of the final runs.

    report             write the three files
    report --check     build them again in memory; exit 1 unless they are byte-identical

It reads only exported files, each checked against the hashes in its seed.json, never a database.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from episodic_memory.core.errors import ValidationError
from episodic_memory.evaluation.export import (
    SCHEMA_VERSION,
    SeedExports,
    csv_bytes,
    decimal,
    file_sha256,
    json_bytes,
    overlap,
    read_exports,
    run_times,
)
from episodic_memory.evaluation.metrics import (
    METRICS,
    AttemptRow,
    interval,
    paired_differences,
    run_metrics,
)
from episodic_memory.evaluation.settings import ARTIFACTS, EvalSettings, load_settings

EXIT_FAILED: Final = 1

_MEMORY: Final = ("vector", "flat", "graph")
_MEMORY_PAIRS: Final = (("graph", "flat"), ("flat", "vector"), ("graph", "vector"))
_TRACKS: Final = ("online", "frozen")
_ROUNDING: Final = 1e-9  # a loss of exactly the margin passes
_BLOCK_METRICS: Final = (
    "success_block_1",
    "success_block_2",
    "success_block_3",
    "success_block_4",
    "repeated_slips",
    "repeated_slips_block_4",
    "glossy_failures",
    "attempts_to_recovery",
    "recovery_censored_blocks",
)
_COST_METRICS: Final = (
    "rerank_p50_ms",
    "rerank_p95_ms",
    "write_p50_ms",
    "write_p95_ms",
    "storage_bytes",
    "audit_completeness",
)
# The outcomes that decide whether one memory variant beats another, and the better direction.
_KEY_METRICS: Final = {
    "success_rate": 1,
    "repeated_slips": -1,
    "return_mean": 1,
    "steps_matte": -1,
}
_TIE_METRICS: Final = ("success_rate", "repeated_slips")
# These hypotheses predict no difference, and not detecting one does not prove there is none.
_NO_DIFFERENCE: Final = frozenset({"H4", "H5", "H6", "H9"})

RunName = tuple[str, str]  # track, condition
Values = Mapping[RunName, Mapping[str, list[float | None]]]  # one value per seed


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """One line of summary.csv: a run's metric, or its paired difference from another run."""

    track: str
    condition: str
    minus_track: str | None
    minus_condition: str | None
    metric: str
    n: int
    mean: float | None
    low: float | None
    high: float | None
    degenerate: bool
    wording: str | None


# --- Summary ---


def build_summary(directory: Path, settings: EvalSettings) -> dict[str, Any]:
    """Every number of the report, from the exports in a run directory.

    Raises:
        OSError: if a file is missing.
        ValidationError: if a seed is missing, a file does not have its recorded hash, the run
            used another config, or the rows contradict each other.
    """
    run = _json(directory / "run.json")
    if run.get("config_sha256") != settings.sha256:
        raise ValidationError(f"{directory} was run with another config")
    if run.get("schema_version") != SCHEMA_VERSION:
        raise ValidationError(f"{directory / 'run.json'} has another schema version")
    seeds = settings.final_seeds if run.get("mode") == "final" else (settings.rehearsal_seed,)
    records = {seed: _json(directory / f"seed-{seed}" / "seed.json") for seed in seeds}
    exports = {seed: _checked_exports(directory, seed, records[seed]) for seed in seeds}
    values = _metric_values(exports, settings)
    comparisons = [
        _comparison(values, first, second, settings) for first, second in _pairs(settings)
    ]
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run": run,
        "seeds": list(seeds),
        "seed_json_sha256": {
            str(seed): file_sha256(directory / f"seed-{seed}" / "seed.json") for seed in seeds
        },
        "commands": list(dict.fromkeys(str(_field(r, "command")) for r in records.values())),
        "overlapping_seeds": [
            seed
            for seed, record in records.items()
            if any(overlap(record, other) for key, other in records.items() if key != seed)
        ],
        "seeds_with_unusable_times": [s for s, r in records.items() if run_times(r) is None],
        "frozen_store_bytes": _store_bytes(records.values()),
        "interruptions": sorted(path.name for path in directory.glob("seed-*.interrupted-*")),
        "config": settings.path.as_posix(),
        "bandwidth": settings.bandwidth,
        "bootstrap": {"resamples": settings.bootstrap_resamples, "seed": settings.bootstrap_seed},
        "margins": {
            "max_success_loss": settings.max_success_loss,
            "max_extra_steps": settings.max_extra_steps,
        },
        "ablations": [c.name for c in settings.conditions if c.is_ablation],
        "results": [
            {
                "track": track,
                "condition": condition,
                "metrics": {
                    metric: _statistics(values[track, condition][metric], settings)
                    for metric in METRICS
                },
            }
            for track, condition in values
        ],
        "comparisons": comparisons,
        "evidence": _evidence(exports, settings),
        "overrides": _overrides(exports, settings),
    }
    lookup = _Lookup(summary)
    summary["primary"] = _primary(lookup, summary["margins"])
    summary["hypotheses"] = _hypotheses(lookup, summary)
    return summary


def _checked_exports(directory: Path, seed: int, record: Mapping[str, Any]) -> SeedExports:
    path = directory / f"seed-{seed}"
    if record.get("run_sha256") != file_sha256(directory / "run.json"):
        raise ValidationError(f"{path} belongs to another run")
    exports = read_exports(path)
    recorded = {name: file_sha256(path / name) for name in exports.files()}
    if record.get("files") != recorded:
        raise ValidationError(f"{path} has a file without its recorded hash")
    return exports


def _field(record: Mapping[str, Any], name: str) -> Any:
    if name not in record:
        raise ValidationError(f"a seed.json lacks {name}")
    return record[name]


def _store_bytes(records: Iterable[Mapping[str, Any]]) -> dict[str, int] | None:
    """The sizes that the seeds recorded for the shared store. None without frozen runs."""
    recorded = [_field(record, "frozen_store_bytes") for record in records]
    sizes = [size for size in recorded if size is not None]
    return {"smallest": min(sizes), "largest": max(sizes)} if sizes else None


def _json(path: Path) -> dict[str, Any]:
    try:
        content = json.loads(path.read_bytes())
    except ValueError as error:
        raise ValidationError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(content, dict):
        raise ValidationError(f"{path} must hold a JSON object")
    return content


def _run_names(settings: EvalSettings) -> list[RunName]:
    return [(track, condition.name) for track, condition in settings.runs]


def _metric_values(exports: Mapping[int, SeedExports], settings: EvalSettings) -> Values:
    values: dict[RunName, dict[str, list[float | None]]] = {
        name: {metric: [] for metric in METRICS} for name in _run_names(settings)
    }
    for seed, export in exports.items():
        runs = {(run.track, run.condition): run for run in export.runs}
        if list(runs) != list(values):
            raise ValidationError(f"seed {seed} does not hold exactly the runs of the config")
        attempts, timings = _by_run(export.attempts), _by_run(export.timings)
        for name, collected in values.items():
            metrics = run_metrics(
                attempts.get(name, []),
                attempts.get(("online", "base"), []),
                timings.get(name, []),
                runs[name],
            )
            for metric, value in metrics.items():
                collected[metric].append(value)
    return values


def _by_run(rows: Iterable[Any]) -> dict[RunName, list[Any]]:
    grouped: dict[RunName, list[Any]] = {}
    for row in rows:
        grouped.setdefault((row.track, row.condition), []).append(row)
    return grouped


def _pairs(settings: EvalSettings) -> list[tuple[RunName, RunName]]:
    """The preregistered paired comparisons, first minus second."""
    runs = _run_names(settings)
    base, rule = ("online", "base"), ("online", "finish_rule")
    online = [run for run in runs if run[0] == "online"]
    pairs = [(run, base) for run in online if run != base]
    pairs += [(("online", variant), rule) for variant in _MEMORY]
    pairs += [(("online", first), ("online", second)) for first, second in _MEMORY_PAIRS]
    pairs += [
        (("online", c.name), ("online", "graph")) for c in settings.conditions if c.is_ablation
    ]
    pairs += [(("frozen", variant), reference) for reference in (base, rule) for variant in _MEMORY]
    pairs += [(("frozen", first), ("frozen", second)) for first, second in _MEMORY_PAIRS]
    return [(first, second) for first, second in pairs if first in runs and second in runs]


def _statistics(values: Sequence[float | None], settings: EvalSettings) -> dict[str, Any]:
    found = interval(values, resamples=settings.bootstrap_resamples, seed=settings.bootstrap_seed)
    return {"values": list(values), **asdict(found)}


def _comparison(
    values: Values, first: RunName, second: RunName, settings: EvalSettings
) -> dict[str, Any]:
    metrics = {}
    for metric in METRICS:
        differences = paired_differences(values[first][metric], values[second][metric])
        entry = _statistics(differences, settings)
        metrics[metric] = entry | {"wording": _wording(entry)}
    return {
        "track": first[0],
        "condition": first[1],
        "minus_track": second[0],
        "minus_condition": second[1],
        "metrics": metrics,
    }


def _wording(entry: Mapping[str, Any]) -> str:
    counted, seeds = entry["n"], len(entry["values"])
    if not counted:
        return "not defined in any seed"
    if _is_identical(entry):
        return f"identical in all {seeds} seeds"
    wording = _defined_wording(entry)
    return wording if counted == seeds else f"{wording}, {counted} of {seeds} seeds"


def _is_identical(entry: Mapping[str, Any]) -> bool:
    """Whether the difference is exactly 0 in every seed of the run."""
    return all(value == 0 for value in entry["values"])


def _defined_wording(entry: Mapping[str, Any]) -> str:
    if not any(entry["values"]):
        return "no difference"
    direction = "higher" if entry["mean"] > 0 else "lower"
    size = _number(abs(entry["mean"]))
    if entry["low"] is None:
        return f"{direction} by {size} in one seed, so there is no interval"
    if entry["low"] <= 0 <= entry["high"]:
        return "no difference detected"
    limits = f"[{_number(entry['low'])}, {_number(entry['high'])}]"
    return f"{direction} by {size}, interval {limits}"


def _evidence(exports: Mapping[int, SeedExports], settings: EvalSettings) -> dict[str, Any]:
    """What the memory variants actually used, pooled over all attempts."""
    rows: dict[RunName, list[AttemptRow]] = {name: [] for name in _run_names(settings)}
    relations: dict[str, Counter[str]] = {track: Counter() for track in _TRACKS}
    for export in exports.values():
        for name, found in _by_run(export.attempts).items():
            rows[name] += found
        for override in export.overrides:
            if override.condition == "graph":
                relations[override.track].update(json.loads(override.graph_relations))
    used = []
    for (track, condition), attempts in rows.items():
        if condition not in _MEMORY:
            continue
        count = len(attempts)
        filled = sum(row.filled_n for row in attempts)
        failures = sum(row.filled_failures for row in attempts)
        used.append(
            {
                "track": track,
                "condition": condition,
                "attempts": count,
                "records": sum(row.evidence_count for row in attempts) / count,
                "retrieved_weight": sum(row.retrieved_weight for row in attempts) / count,
                "filled_weight": sum(row.filled_weight for row in attempts) / count,
                "total_weight": sum(row.evidence_weight for row in attempts) / count,
                "capped_candidates": sum(row.capped_candidates for row in attempts) / count,
                "filled_records": filled,
                "filled_failure_share": failures / filled if filled else None,
            }
        )
    same = []
    for track in _TRACKS:
        for first, second in _MEMORY_PAIRS:
            if (track, first) in rows and (track, second) in rows:
                first_rows, second_rows = rows[track, first], rows[track, second]
                equal = sum(
                    a.evidence_key == b.evidence_key
                    for a, b in zip(first_rows, second_rows, strict=True)
                )
                same.append(
                    {
                        "track": track,
                        "first": first,
                        "second": second,
                        "share": equal / len(first_rows),
                    }
                )
    return {
        "used": used,
        "same_evidence": same,
        "graph_override_paths": {
            track: dict(sorted(counts.items())) for track, counts in relations.items()
        },
    }


def _overrides(exports: Mapping[int, SeedExports], settings: EvalSettings) -> dict[str, Any]:
    rows = [row for export in exports.values() for row in export.overrides]
    attempts = [row for export in exports.values() for row in export.attempts if row.override]
    made, listed = (
        sorted((row.track, row.condition, row.seed, row.index) for row in side)
        for side in (attempts, rows)
    )
    if made != listed:
        raise ValidationError("overrides.csv does not hold exactly one row per override")
    per_run = Counter((row.track, row.condition) for row in attempts)
    effects = Counter((row.track, row.condition, row.effect) for row in rows)
    graph = [row for row in rows if (row.track, row.condition) == ("online", "graph")]
    examples = [row for row in graph if row.effect == "correct"] or graph or rows
    return {
        "total": len(attempts),
        "rows": len(rows),
        "counts": [
            {
                "track": track,
                "condition": condition,
                "overrides": per_run[track, condition],
                **{e: effects[track, condition, e] for e in ("correct", "neutral", "harmful")},
            }
            for track, condition in _run_names(settings)
        ],
        "example": asdict(examples[0]) if examples else None,
        "harmful": [asdict(row) for row in rows if row.effect == "harmful"],
    }


# --- Claims ---


class _Lookup:
    """Finds results and comparisons of a summary by name."""

    def __init__(self, summary: Mapping[str, Any]) -> None:
        self._results = {(r["track"], r["condition"]): r["metrics"] for r in summary["results"]}
        self._comparisons = {
            ((c["track"], c["condition"]), (c["minus_track"], c["minus_condition"])): c["metrics"]
            for c in summary["comparisons"]
        }

    def result(self, run: RunName, metric: str) -> dict[str, Any] | None:
        found = self._results.get(run)
        return None if found is None else found[metric]

    def difference(self, first: RunName, second: RunName, metric: str) -> dict[str, Any] | None:
        found = self._comparisons.get((first, second))
        return None if found is None else found[metric]


Entry = Mapping[str, Any] | None
_BASE: Final = ("online", "base")
_RULE: Final = ("online", "finish_rule")
_GRAPH: Final = ("online", "graph")


def _holds(entry: Entry, test: Callable[[float, float], bool]) -> bool | None:
    """Whether the interval's limits pass the test. None without an interval."""
    if entry is None or entry["low"] is None:
        return None
    return test(entry["low"], entry["high"])


def _all(results: Iterable[bool | None]) -> bool | None:
    """False if any is False, else None if any is None or there are none, else True."""
    collected = list(results)
    if False in collected:
        return False
    return None if None in collected or not collected else True


def _negated(result: bool | None) -> bool | None:
    return None if result is None else not result


def _matte_checks(lookup: _Lookup, run: RunName, margins: Mapping[str, float]) -> list[bool | None]:
    loss, extra = margins["max_success_loss"], margins["max_extra_steps"]
    return [
        _holds(
            lookup.difference(run, _BASE, "success_matte"), lambda low, _: low >= -loss - _ROUNDING
        ),
        _holds(
            lookup.difference(run, _BASE, "steps_matte"), lambda _, high: high <= extra + _ROUNDING
        ),
    ]


def _primary(lookup: _Lookup, margins: Mapping[str, float]) -> dict[str, Any]:
    slips = lookup.difference(_GRAPH, _BASE, "repeated_slips")
    met = [_fewer(slips), *_matte_checks(lookup, _GRAPH, margins)]
    metrics = ("repeated_slips", "success_matte", "steps_matte")
    rules = (
        "upper limit below 0",
        f"lower limit at least {-margins['max_success_loss']}",
        f"upper limit at most {margins['max_extra_steps']}",
    )
    return {
        "supported": _all(met),
        "conditions": [
            {
                "metric": metric,
                "rule": rule,
                "met": result,
                "difference": lookup.difference(_GRAPH, _BASE, metric),
            }
            for metric, rule, result in zip(metrics, rules, met, strict=True)
        ],
    }


def _fewer(entry: Entry) -> bool | None:
    return _holds(entry, lambda _, high: high < 0)


def _undetected(entry: Entry) -> bool | None:
    return _holds(entry, lambda low, high: low <= 0 <= high)


def _hypotheses(lookup: _Lookup, summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    margins = summary["margins"]
    difference = lookup.difference

    def details(pairs: Iterable[tuple[RunName, RunName]], *metrics: str) -> list[str]:
        return [
            f"{_name(first)} minus {_name(second)}, {metric}: {_marked(entry)}"
            for first, second in pairs
            for metric in metrics
            if (entry := difference(first, second, metric)) is not None
        ]

    def hypothesis(
        name: str, statement: str, holds: bool | None, detail: list[str]
    ) -> dict[str, Any]:
        return {
            "name": name,
            "statement": statement,
            "verdict": _verdict(holds, predicts_no_difference=name in _NO_DIFFERENCE),
            "details": detail,
        }

    others = [("online", "vector"), ("online", "flat"), *(("frozen", v) for v in _MEMORY)]
    memory = [(track, variant) for track in _TRACKS for variant in _MEMORY]
    pairs = [((track, a), (track, b)) for track in _TRACKS for a, b in _MEMORY_PAIRS]
    no_calibration = ("online", "no_calibration")
    no_finish, shuffled = ("online", "no_finish"), ("online", "shuffled_memory")
    minor = [
        ("online", name) for name in ("no_recent_history", "critic_return_only", "critic_risk_only")
    ]
    lost = _lost_share(lookup, shuffled)
    against_rule = [
        _all(
            (
                _holds(difference(run, _RULE, "success_rate"), lambda low, _: low <= 0),
                _holds(difference(run, _RULE, "repeated_slips"), lambda _, high: high >= 0),
            )
        )
        for run in memory
    ]
    return [
        hypothesis(
            "H1",
            "Online, graph repeats fewer glossy slips than base (primary).",
            _fewer(difference(_GRAPH, _BASE, "repeated_slips")),
            details([(_GRAPH, _BASE)], "repeated_slips"),
        ),
        hypothesis(
            "H2",
            "So do vector and flat, and all three memory variants in the frozen track.",
            _all(_fewer(difference(run, _BASE, "repeated_slips")) for run in others),
            details([(run, _BASE) for run in others], "repeated_slips"),
        ),
        hypothesis(
            "H3",
            "Graph keeps matte success and steps within the margins.",
            _all(_matte_checks(lookup, _GRAPH, margins)),
            details([(_GRAPH, _BASE)], "success_matte", "steps_matte"),
        ),
        hypothesis(
            "H4",
            "No memory variant beats finish_rule: none has a detected gain in success rate or "
            "in repeated slips.",
            _all(against_rule),
            details([(run, _RULE) for run in memory], *_TIE_METRICS),
        ),
        hypothesis(
            "H5",
            "Graph, flat and vector tie: no detected difference in success rate or repeated "
            "slips, in either track.",
            _all(_undetected(difference(a, b, m)) for a, b in pairs for m in _TIE_METRICS),
            details(pairs, *_TIE_METRICS),
        ),
        hypothesis(
            "H6",
            "Without calibration, graph behaves like base: no detected difference in success "
            "rate or return.",
            _all(
                _undetected(difference(no_calibration, _BASE, metric))
                for metric in ("success_rate", "return_mean")
            ),
            details([(no_calibration, _BASE)], "success_rate", "return_mean"),
        ),
        hypothesis(
            "H7",
            "Without finish, graph fails the matte check against base.",
            _negated(_all(_matte_checks(lookup, no_finish, margins))),
            details([(no_finish, _BASE)], "success_matte", "steps_matte"),
        ),
        hypothesis(
            "H8",
            "Shuffled memory loses more than half of graph's reduction in repeated slips.",
            None if lost is None else lost > 0.5,
            ["share lost: not defined" if lost is None else f"share lost: {_number(lost)}"]
            + details([(shuffled, _GRAPH)], "repeated_slips"),
        ),
        hypothesis(
            "H9",
            "Without recent history, or with a critic that uses return or risk only, graph is "
            "unchanged: no detected difference in success rate or repeated slips.",
            _all(_undetected(difference(run, _GRAPH, m)) for run in minor for m in _TIE_METRICS),
            details([(run, _GRAPH) for run in minor], *_TIE_METRICS),
        ),
    ]


def _lost_share(lookup: _Lookup, run: RunName) -> float | None:
    """The share of graph's reduction in repeated slips that another run does not have.

    None if graph has no reduction.
    """
    entries = [lookup.result(name, "repeated_slips") for name in (_BASE, _GRAPH, run)]
    if any(entry is None for entry in entries):
        return None
    base, graph, other = (float(entry["mean"]) for entry in entries if entry is not None)
    return (other - graph) / (base - graph) if base > graph else None


# --- Report ---


def render_report(summary: Mapping[str, Any]) -> str:
    """The report in Markdown. Every number comes from the summary."""
    lookup = _Lookup(summary)
    ablations = summary["ablations"]
    results = [(r["track"], r["condition"]) for r in summary["results"]]
    online = [run for run in results if run[0] == "online" and run[1] not in ablations]
    frozen = [run for run in results if run[0] == "frozen"]
    changed = [_GRAPH, *(run for run in results if run[1] in ablations)]
    seeds = summary["seeds"]
    mode = summary["run"]["mode"]
    lines = [
        "# Evaluation report",
        "",
        f"{len(seeds)} paired {mode} seeds: {_ranges(seeds)}. The unit of analysis is the run: "
        "one seed under one condition. Cells show the mean over seeds, its 95% percentile "
        "bootstrap interval and the number of seeds. An asterisk after an interval, here or in "
        "a paired difference, means that it shows no variation between seeds, which is not "
        "certainty. The same holds for differences that are identical in all seeds. n/a "
        "means the metric is not defined.",
    ]
    if mode != "final":
        lines += ["", "**This is a rehearsal on a tuning seed, not a result.**"]

    lines += ["", "## 1. Primary claim", "", *_primary_lines(summary["primary"])]
    lines += ["", "## 2. Online results", "", *_table(lookup, online, METRICS)]
    lines += ["", "The ablations are in section 7. Paired differences from base:", ""]
    lines += _comparison_lines(lookup, [(run, _BASE) for run in online if run != _BASE])
    lines += ["", "Paired differences from finish_rule:", ""]
    lines += _comparison_lines(lookup, [(("online", v), _RULE) for v in _MEMORY])

    lines += [
        "",
        "## 3. Frozen results",
        "",
        "All three variants read the same store of calibration records from other seeds. They "
        "are compared with the online base and finish_rule runs of the same seeds, which use "
        "no memory.",
        "",
        *_table(lookup, frozen, METRICS),
        "",
    ]
    lines += _comparison_lines(lookup, [(run, ref) for ref in (_BASE, _RULE) for run in frozen])

    lines += [
        "",
        "## 4. Success by block, slips and recovery",
        "",
        "Blocks 1 and 3 are matte, 2 and 4 glossy. A repeated slip is a glossy slip after an "
        "earlier glossy slip in the run's records. Recovery is the position of the first "
        "success in a glossy block, and a censored block has none and counts as its length.",
        "",
        *_table(lookup, results, _BLOCK_METRICS),
    ]
    lines += ["", "## 5. Graph against flat", "", *_graph_lines(lookup, summary["evidence"])]
    lines += [
        "",
        "## 6. Vector against flat and graph",
        "",
        "Vector takes up to 16 nearest records at full similarity. Flat and graph take 8 and "
        "fill up to 8 more at a quarter of their similarity. Before the shared cap of 8, the "
        "largest possible totals are therefore 16 for vector and 10 for flat and graph.",
        "",
        *_comparison_lines(
            lookup,
            [((t, a), (t, b)) for t in _TRACKS for a, b in _MEMORY_PAIRS if b == "vector"],
        ),
    ]
    lines += ["", "## 7. Ablations", "", *_table(lookup, changed, METRICS)]
    lines += ["", "Paired differences from graph:", ""]
    lines += _comparison_lines(lookup, [(run, _GRAPH) for run in changed[1:]])
    lines += ["", "Paired differences from base:", ""]
    lines += _comparison_lines(lookup, [(run, _BASE) for run in changed[1:]])
    lines += ["", "## 8. Overrides", "", *_override_lines(summary["overrides"])]
    lines += [
        "",
        "## 9. Latency, storage and audit",
        "",
        "Times are measured on online attempts only. Audit completeness includes calibration: "
        "an audit is complete when the store is consistent and the logged evidence gives the "
        "same scores and choice again.",
        "",
        *_table(lookup, results, _COST_METRICS),
        "",
        _overlap_line(
            summary["overlapping_seeds"],
            summary["seeds_with_unusable_times"],
            summary["interruptions"],
        ),
    ]
    if summary["frozen_store_bytes"] is not None:
        lines += ["", _store_line(**summary["frozen_store_bytes"])]
    lines += [
        "",
        "## 10. Hypotheses",
        "",
        "Some hypotheses predict no difference. Not detecting one does not prove there is none, "
        "so the verdict on them is contradicted or not contradicted.",
        "",
    ]
    for entry in summary["hypotheses"]:
        lines += [f"**{entry['name']}: {entry['verdict']}.** {entry['statement']}", ""]
        lines += [f"- {detail}" for detail in entry["details"]] + [""]
    lines += ["## 11. Provenance and limits", "", *_provenance_lines(summary)]
    return "\n".join(lines) + "\n"


def _overlap_line(
    seeds: Sequence[int], unusable: Sequence[int], interruptions: Sequence[str]
) -> str:
    sentences = []
    if seeds:
        sentences.append(
            f"These seeds overlapped in time with another seed: {', '.join(map(str, seeds))}. "
            "Their latencies include that load."
        )
    elif not unusable:
        sentences.append("No finished seeds ran at the same time.")
    if unusable:
        sentences.append(
            "The recorded times of these seeds are unusable, because the finish is before the "
            f"start: {', '.join(map(str, unusable))}. Their overlap with other seeds is not known."
        )
    if interruptions:
        sentences.append("Overlap with interrupted attempts is not known.")
    return " ".join(sentences)


def _store_line(smallest: int, largest: int) -> str:
    line = "storage_bytes of a frozen run leaves out the shared store that it reads, which has "
    if smallest == largest:
        return f"{line}{largest:,} bytes, trajectories included."
    return (
        f"{line}{smallest:,} to {largest:,} bytes, trajectories included. The sizes recorded by "
        "the seeds differ."
    )


def _primary_lines(primary: Mapping[str, Any]) -> list[str]:
    lines = [
        f"**{_verdict(primary['supported']).capitalize()}.** The claim: online, graph memory "
        "repeats fewer glossy slips than base without losing matte success or time. All three "
        "conditions must hold for graph minus base.",
        "",
        "| Metric | Difference | Rule | Met |",
        "|---|---|---|---|",
    ]
    for condition in primary["conditions"]:
        met = {True: "yes", False: "no", None: "undefined"}[condition["met"]]
        lines.append(
            f"| {condition['metric']} | {_cell(condition['difference'])} | {condition['rule']} "
            f"| {met} |"
        )
    return lines


def _graph_lines(lookup: _Lookup, evidence: Mapping[str, Any]) -> list[str]:
    lines = []
    for track in _TRACKS:
        first, second = (track, "graph"), (track, "flat")
        entries = {m: lookup.difference(first, second, m) for m in _KEY_METRICS}
        if None in entries.values():
            continue
        lines += [f"**{track.capitalize()}: {_graph_verdict(entries)}**", ""]
        lines += [f"- {m}: {_marked(e)}" for m, e in entries.items() if e is not None] + [""]
    lines += [
        "All paired differences:",
        "",
        *_comparison_lines(lookup, [((t, "graph"), (t, "flat")) for t in _TRACKS]),
        "",
        "Evidence actually used, as means per candidate over all attempts. Weights are after "
        "the cap. The capped column counts candidates per attempt, out of 12.",
        "",
        "| Run | Records | Retrieved weight | Filled weight | Total weight | Capped "
        "| Filled records in total | Failures among them |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for used in evidence["used"]:
        names = ("records", "retrieved_weight", "filled_weight", "total_weight")
        cells = [_number(used[name]) for name in (*names, "capped_candidates")]
        cells += [str(used["filled_records"]), _number(used["filled_failure_share"])]
        lines.append(f"| {used['track']}/{used['condition']} | {' | '.join(cells)} |")
    lines += ["", "Share of attempts in which every candidate had the same evidence records:", ""]
    lines += [
        f"- {same['track']}, {same['first']} and {same['second']}: {_number(same['share'])}"
        for same in evidence["same_evidence"]
    ]
    lines += ["", "Graph paths of the selected candidate by relation, over graph's overrides:", ""]
    for track, counts in evidence["graph_override_paths"].items():
        listed = ", ".join(f"{relation} {number}" for relation, number in counts.items())
        lines.append(f"- {track}: {listed or 'no overrides'}")
    return lines


def _graph_verdict(entries: Mapping[str, Entry]) -> str:
    """Says plainly whether graph beat flat, on the outcome metrics that decide it."""
    better: list[str] = []
    worse: list[str] = []
    untested = False
    for metric, entry in entries.items():
        assert entry is not None  # the caller checked
        if not any(value for value in entry["values"] if value is not None):
            continue
        if entry["low"] is None:
            untested = True
        elif not entry["low"] <= 0 <= entry["high"]:
            gain = entry["mean"] * _KEY_METRICS[metric] > 0
            (better if gain else worse).append(metric)
    if better and worse:
        return f"graph beat flat on {', '.join(better)} and lost on {', '.join(worse)}."
    if better:
        return f"graph beat flat on {', '.join(better)}."
    if worse:
        return f"graph lost to flat on {', '.join(worse)}."
    if untested:
        return "one seed cannot show whether graph beats flat."
    if all(entry is not None and _is_identical(entry) for entry in entries.values()):
        return "graph did not beat flat. The outcomes below are identical in every seed."
    return "graph did not beat flat. No difference was detected."


def _override_lines(overrides: Mapping[str, Any]) -> list[str]:
    lines = [
        "An override is correct if it succeeded where base failed on the same attempt, harmful "
        "if it failed where base succeeded, and otherwise neutral.",
        "",
        "| Run | Overrides | Correct | Neutral | Harmful |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {c['track']}/{c['condition']} | {c['overrides']} | {c['correct']} | {c['neutral']} "
        f"| {c['harmful']} |"
        for c in overrides["counts"]
    ]
    lines += [
        "",
        f"The runs made {overrides['total']} overrides, and the overrides.csv files hold "
        f"{overrides['rows']} rows, one per override, each with its evidence IDs, scores and "
        "explanation.",
        "",
        "### Worked example",
        "",
    ]
    example = overrides["example"]
    if example is None:
        lines.append("There was no override.")
    else:
        lines += [_override_line(example), ""]
        lines += ["| Field | Value |", "|---|---|"]
        lines += [
            f"| {name} | {_plain(value)} |"
            for name, value in example.items()
            if name != "explanation"
        ]
    lines += ["", f"### Harmful overrides ({len(overrides['harmful'])})", ""]
    lines += [f"- {_override_line(row)}" for row in overrides["harmful"]] or ["None."]
    return lines


def _override_line(row: Mapping[str, Any]) -> str:
    return (
        f"{row['track']}/{row['condition']}, seed {row['seed']}, attempt {row['index']}, "
        f"decision {row['decision_id']}: {row['explanation']} "
        f"Result: {row['outcome']}. Base result: {row['base_outcome']}."
    )


def _provenance_lines(summary: Mapping[str, Any]) -> list[str]:
    run = summary["run"]
    interruptions = summary["interruptions"]
    lines = [
        "**Interruptions.** "
        + (
            "These unfinished attempts at a seed were kept, and the seed was run again from the "
            f"start: {', '.join(interruptions)}."
            if interruptions
            else "None. Every seed was completed by the process that started it."
        ),
        "",
        "**Deviations.** Every seed, condition, metric and comparison in the config is reported "
        "here, and no seed is excluded. This program cannot detect any other deviation from the "
        "preregistration.",
        "",
        "**Limits**",
        "",
        "- Finish predicts the regime perfectly, so finish_rule is close to a ceiling. Whether a "
        "memory variant beat it is the verdict on H4 in section 10.",
        "- Outcomes are nearly deterministic for a grasp and finish, and the friction window in "
        "which the two grasps differ is narrow.",
        "- Calibration shows glossy cubes before the first block, so recovery can be immediate. "
        "Nothing explores later, so a run without calibration cannot learn that cautious works.",
        "- With one object and one finish cue, graph and flat can reach nearly the same records.",
        "- Cube z is left out of the context because it reveals the hidden cube size.",
        "",
        "**Commands**",
        "",
        "```bash",
        *dict.fromkeys((run["command"], *summary["commands"])),
        f"uv run python -m episodic_memory.evaluation.report --config {summary['config']}",
        "```",
        "",
        "A batch that finished no seed is not shown, unless it was the first.",
        "",
        "**Hashes and versions**",
        "",
        f"- commit: {run['commit']}",
        f"- started: {run['started_at']}",
    ]
    lines += [
        f"- {name}: {run[name]}"
        for name in (
            "config_sha256",
            "preregistration_sha256",
            "regimes_sha256",
            "frozen_store_sha256",
            "source_sha256",
        )
    ]
    lines += [f"- {name}: {version}" for name, version in run["versions"].items()]
    lines += [
        f"- bandwidth: {summary['bandwidth']}",
        f"- bootstrap: {summary['bootstrap']['resamples']} resamples, "
        f"seed {summary['bootstrap']['seed']}",
    ]
    lines += [
        f"- seed {seed}, seed.json: {sha256}"
        for seed, sha256 in summary["seed_json_sha256"].items()
    ]
    return lines


def _table(lookup: _Lookup, runs: Sequence[RunName], metrics: Sequence[str]) -> list[str]:
    lines = [
        f"| Metric | {' | '.join(_name(run) for run in runs)} |",
        "|---" * (len(runs) + 1) + "|",
    ]
    for metric in metrics:
        cells = [_cell(lookup.result(run, metric)) for run in runs]
        lines.append(f"| {metric} | {' | '.join(cells)} |")
    return lines


def _comparison_lines(lookup: _Lookup, pairs: Sequence[tuple[RunName, RunName]]) -> list[str]:
    present = [pair for pair in pairs if lookup.difference(*pair, METRICS[0]) is not None]
    names = [f"{_name(first)} minus {_name(second)}" for first, second in present]
    lines = [f"| Metric | {' | '.join(names)} |", "|---" * (len(names) + 1) + "|"]
    for metric in METRICS:
        entries = [lookup.difference(first, second, metric) for first, second in present]
        cells = [_marked(entry) for entry in entries if entry is not None]
        lines.append(f"| {metric} | {' | '.join(cells)} |")
    return lines


def _cell(entry: Entry) -> str:
    if entry is None or entry["mean"] is None:
        return "n/a"
    mean = _number(entry["mean"])
    counted, total = entry["n"], len(entry["values"])
    seeds = str(counted) if counted == total else f"{counted} of {total} seeds"
    if entry["low"] is None:
        return f"{mean} ({seeds})"
    star = "*" if entry["degenerate"] else ""
    return f"{mean} [{_number(entry['low'])}, {_number(entry['high'])}]{star} ({seeds})"


def _marked(entry: Mapping[str, Any]) -> str:
    """The wording of a paired difference, with an asterisk if its interval has no spread."""
    wording = str(entry["wording"])
    return wording.replace("]", "]*") if entry["degenerate"] else wording


def _number(value: float | None) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return decimal(value, 3)


def _plain(value: object) -> str:
    return _number(value) if isinstance(value, float) else str(value)


def _name(run: RunName) -> str:
    return "/".join(run)


def _verdict(holds: bool | None, *, predicts_no_difference: bool = False) -> str:
    if holds is None:
        return "undefined"
    if predicts_no_difference:
        return "not contradicted" if holds else "contradicted"
    return "supported" if holds else "not supported"


def _ranges(seeds: Sequence[int]) -> str:
    first, last = seeds[0], seeds[-1]
    if list(seeds) == list(range(first, last + 1)) and len(seeds) > 1:
        return f"{first} to {last}"
    return ", ".join(map(str, seeds))


# --- Files and command line ---


def summary_rows(summary: Mapping[str, Any]) -> list[SummaryRow]:
    """Every result and comparison as one line each."""
    return [
        SummaryRow(
            track=block["track"],
            condition=block["condition"],
            minus_track=block.get("minus_track"),
            minus_condition=block.get("minus_condition"),
            metric=metric,
            n=entry["n"],
            mean=entry["mean"],
            low=entry["low"],
            high=entry["high"],
            degenerate=entry["degenerate"],
            wording=entry.get("wording"),
        )
        for block in (*summary["results"], *summary["comparisons"])
        for metric, entry in block["metrics"].items()
    ]


def build_files(directory: Path, settings: EvalSettings) -> dict[str, bytes]:
    """The content of the three published files."""
    summary = build_summary(directory, settings)
    return {
        "summary.json": json_bytes(summary),
        "summary.csv": csv_bytes(SummaryRow, summary_rows(summary)),
        "report.md": render_report(summary).encode(),
    }


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="episodic_memory.evaluation.report")
    parser.add_argument("--config", type=Path, default=Path("configs/eval_final.toml"))
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args(arguments)
    try:
        files = build_files(ARTIFACTS / "final", load_settings(options.config))
        if options.check:
            changed = [n for n, new in files.items() if (ARTIFACTS / n).read_bytes() != new]
            if changed:
                print(f"FAIL: {', '.join(changed)} cannot be regenerated", file=sys.stderr)
                return EXIT_FAILED
            print("summary.json, summary.csv and report.md are byte-identical")
            return 0
    except (OSError, ValidationError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return EXIT_FAILED
    for name, content in files.items():
        (ARTIFACTS / name).write_bytes(content)
        print(f"wrote {ARTIFACTS / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
