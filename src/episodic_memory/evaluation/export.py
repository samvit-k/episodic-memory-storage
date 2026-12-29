"""Turns the databases of one seed into the exported rows, and checks both.

Everything but three measured values (write time, wall time, peak memory) is rebuilt from the
databases, so an export can be checked without trusting the run that wrote it.
"""

import csv
import hashlib
import io
import json
import math
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import astuple, dataclass, fields
from datetime import datetime, timedelta
from pathlib import Path
from types import NoneType
from typing import Any, Final, TypeVar, get_args, get_type_hints

import numpy as np

from episodic_memory.adapters.lift.memory_schema import to_core_candidates
from episodic_memory.adapters.lift.regimes import LiftSetup
from episodic_memory.core.config import MemoryConfig
from episodic_memory.core.critic import decide, score_candidate
from episodic_memory.core.errors import ValidationError
from episodic_memory.core.types import SUCCESS_LABEL, Candidate, Evidence, EvidenceRecord
from episodic_memory.evaluation.evidence_sources import shuffled_donors
from episodic_memory.evaluation.metrics import SLIP_LABEL, AttemptRow, RunRow, TimingRow
from episodic_memory.evaluation.scheduler import ONLINE_BLOCKS
from episodic_memory.evaluation.settings import (
    Condition,
    EvalSettings,
    Mode,
    Track,
    condition_config,
    frozen_source_runs,
    is_calibrated,
)
from episodic_memory.policies.calibration import ATTEMPTS_PER_CELL, FINISHES
from episodic_memory.policies.scripted_grasp import propose
from episodic_memory.storage.sqlite_store import check_store

SCHEMA_VERSION: Final = 1  # of run.json, seed.json and the summaries
_TOLERANCE: Final = 1e-9
_KEY_DIGITS: Final = 16
_HIDDEN_COLUMNS: Final = (
    "hidden_regime",
    "hidden_friction",
    "hidden_mass_kg",
    "hidden_cube_size_m",
)

Row = TypeVar("Row")
Outcomes = Mapping[int, tuple[bool, float]]  # decision ID -> succeeded, return


@dataclass(frozen=True, slots=True)
class OverrideRow:
    """One memory override. The fields are the columns of overrides.csv."""

    track: str
    condition: str
    seed: int
    index: int
    decision_id: int
    finish: str
    base_candidate_id: str
    selected_candidate_id: str
    base_final: float
    selected_final: float
    margin: float
    base_return: float
    base_risk: float
    base_support: float
    selected_return: float
    selected_risk: float
    selected_support: float
    uncertainty: float | None
    base_evidence_ids: str  # JSON array
    selected_evidence_ids: str  # JSON array
    graph_relations: str  # JSON object: the selected candidate's paths per relation
    outcome: str
    base_outcome: str  # of the paired base run
    effect: str  # correct, harmful or neutral
    explanation: str


@dataclass(frozen=True, slots=True)
class CalibrationRow:
    """One calibration attempt, shared by every calibrated run of the seed."""

    seed: int
    index: int
    finish: str
    candidate_id: str
    candidate_family: str
    outcome: str
    return_value: float
    steps: int
    condition_key: str


@dataclass(frozen=True, slots=True)
class Measured:
    """What the databases do not hold about one run."""

    write_ms: tuple[float, ...]  # one per online attempt
    wall_s: float
    peak_rss_bytes: int


@dataclass(frozen=True, slots=True)
class SeedExports:
    """Every exported row of one seed."""

    attempts: tuple[AttemptRow, ...]
    overrides: tuple[OverrideRow, ...]
    calibration: tuple[CalibrationRow, ...]
    timings: tuple[TimingRow, ...]
    runs: tuple[RunRow, ...]

    def files(self) -> dict[str, bytes]:
        """The content of every export file by name."""
        return {
            f"{field.name}.csv": csv_bytes(ROW_TYPES[field.name], getattr(self, field.name))
            for field in fields(self)
        }


ROW_TYPES: Final[dict[str, type[Any]]] = {
    "attempts": AttemptRow,
    "overrides": OverrideRow,
    "calibration": CalibrationRow,
    "timings": TimingRow,
    "runs": RunRow,
}
# Byte-identical whenever a seed is repeated. The other two files hold durations.
DETERMINISTIC_FILES: Final = ("attempts.csv", "overrides.csv", "calibration.csv")


# --- Formats ---


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decimal(value: float, least: int) -> str:
    """The value with `least` decimals, or as many as it takes to show two significant digits."""
    decimals = least if value == 0 else max(least, 1 - math.floor(math.log10(abs(value))))
    return f"{value:.{decimals}f}"


def json_bytes(content: Mapping[str, Any]) -> bytes:
    return (json.dumps(content, indent=1, allow_nan=False) + "\n").encode()


def csv_bytes(row_type: type[Any], rows: Sequence[Any]) -> bytes:
    """Header and rows. Floats are written as repr, None as empty and booleans as 0 or 1."""
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(field.name for field in fields(row_type))
    writer.writerows([_cell(value) for value in astuple(row)] for row in rows)
    return stream.getvalue().encode()


def read_rows(path: Path, row_type: type[Row]) -> tuple[Row, ...]:
    """The rows of an export file.

    Raises:
        OSError: if the file cannot be read.
        ValidationError: if its columns or a value do not fit the row type.
    """
    with path.open(newline="", encoding="utf-8") as stream:
        lines = list(csv.reader(stream))
    types = get_type_hints(row_type)
    if not lines or lines[0] != list(types):
        raise ValidationError(f"{path} does not have the columns of {row_type.__name__}")
    try:
        return tuple(
            row_type(*(_parse(cell, kind) for cell, kind in zip(line, types.values(), strict=True)))
            for line in lines[1:]
        )
    except ValueError as error:
        raise ValidationError(f"{path}: {error}") from error


def trajectory_files(database: Path) -> list[Path]:
    """A store's trajectory files. Hidden files, which a file manager may add, do not count."""
    return list(database.with_name(f"{database.name}_trajectories").glob("[!.]*.npz"))


def run_times(record: Mapping[str, Any]) -> tuple[datetime, datetime] | None:
    """When a seed started and finished, from its seed.json.

    None if it finished before it started, because the system clock was set back meanwhile.

    Raises:
        ValidationError: if a time is missing or is not in UTC.
    """
    try:
        started, finished = (
            datetime.fromisoformat(record[name]) for name in ("started_at", "finished_at")
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValidationError(f"seed.json has no valid start and finish: {error!r}") from error
    if started.utcoffset() != timedelta(0) or finished.utcoffset() != timedelta(0):
        raise ValidationError("the times in seed.json must be in UTC")
    return None if finished < started else (started, finished)


def overlap(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool | None:
    """Whether the seeds of two seed.json files ran at the same time, even briefly.

    None if the times of either are unusable.
    """
    times, others = run_times(first), run_times(second)
    if times is None or others is None:
        return None
    return times[0] < others[1] and others[0] < times[1]


def read_exports(directory: Path) -> SeedExports:
    """The exports of a finished seed directory."""
    rows = {name: read_rows(directory / f"{name}.csv", kind) for name, kind in ROW_TYPES.items()}
    return SeedExports(**rows)


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(int(value))
    return repr(value) if isinstance(value, float) else str(value)


def _parse(cell: str, kind: Any) -> Any:
    options = get_args(kind) or (kind,)
    if cell == "" and NoneType in options:
        return None
    if options[0] is bool:
        if cell not in ("0", "1"):
            raise ValueError(f"a boolean must be 0 or 1, got {cell!r}")
        return cell == "1"
    return options[0](cell)


# --- From databases to rows ---


@dataclass(frozen=True, slots=True)
class _Record:
    """The true facts about a stored attempt that retrieval is judged by."""

    decision_id: int
    finish: str
    family: str
    outcome: str
    return_value: float

    @property
    def succeeded(self) -> bool:
        return self.outcome == SUCCESS_LABEL

    @property
    def is_glossy_slip(self) -> bool:
        return self.finish == "glossy" and self.outcome == SLIP_LABEL


@dataclass(frozen=True, slots=True)
class _RunExport:
    attempts: list[AttemptRow]
    overrides: list[dict[str, Any]]  # without the columns that need the base run
    calibration: tuple[CalibrationRow, ...]
    timings: list[TimingRow]
    run: RunRow


def database_name(track: Track, condition: Condition) -> str:
    return f"{track}-{condition.name}.sqlite"


def export_seed(
    directory: Path,
    seed: int,
    settings: EvalSettings,
    setup: LiftSetup,
    measured: Mapping[tuple[str, str], Measured],
    *,
    mode: Mode,
) -> tuple[SeedExports, list[str]]:
    """Read every database in `directory/db`. Returns the rows and the problems found on the way.

    Raises:
        EpisodicMemoryError: if a database cannot be read or belongs to another config.
        OSError, ValueError, KeyError: if a stored row is damaged beyond a readable export.
    """
    exports: dict[tuple[str, str], _RunExport] = {}
    problems: list[str] = []
    for track, condition in settings.runs:
        config = condition_config(condition, track, seed, setup, settings, mode=mode)
        path = directory / "db" / database_name(track, condition)
        run = (track, condition.name)
        exports[run], found = _export_run(
            path, track, condition, config, settings, setup, measured[run]
        )
        problems += [f"{track}/{condition.name}: {problem}" for problem in found]

    calibrations = {
        run: export.calibration for run, export in exports.items() if export.calibration
    }
    shared = next(iter(calibrations.values()), ())
    problems += [
        f"{'/'.join(run)}: the calibration differs from the first calibrated run"
        for run, calibration in calibrations.items()
        if calibration != shared
    ]
    base = {row.index: row.outcome for row in exports["online", "base"].attempts}
    rows = SeedExports(
        attempts=tuple(row for export in exports.values() for row in export.attempts),
        overrides=tuple(
            _with_effect(columns, base[columns["index"]])
            for export in exports.values()
            for columns in export.overrides
        ),
        calibration=shared,
        timings=tuple(row for export in exports.values() for row in export.timings),
        runs=tuple(export.run for export in exports.values()),
    )
    return rows, problems


def _export_run(
    path: Path,
    track: Track,
    condition: Condition,
    config: MemoryConfig,
    settings: EvalSettings,
    setup: LiftSetup,
    measured: Measured,
) -> tuple[_RunExport, list[str]]:
    is_frozen = track == "frozen"
    evidence_ids = range(1, settings.frozen_store_records + 1) if is_frozen else None
    issues = check_store(path, config, evidence_ids=evidence_ids)
    problems = [f"decision {i.decision_id}: {i.kind}: {i.detail}" for i in issues]
    inconsistent = {issue.decision_id for issue in issues}

    runs = _select(path, "SELECT run_id, status, memory_mode FROM runs")
    if [(run["run_id"], run["status"], run["memory_mode"]) for run in runs] != [
        (config.run_id, "finished", track)
    ]:
        problems.append("the file must hold exactly this run, finished and in its memory mode")
    decisions = _select(path, "SELECT * FROM decisions ORDER BY decision_id")
    audits = {row["decision_id"]: row for row in _select(path, "SELECT * FROM audit_entries")}
    own = _records(decisions)
    shared = _frozen_records(settings) if is_frozen else []
    candidates = to_core_candidates(propose(setup.grasp))

    attempts: list[AttemptRow] = []
    overrides: list[dict[str, Any]] = []
    calibration: list[CalibrationRow] = []
    audits_ok = 0
    for decision in decisions:
        decision_id = decision["decision_id"]
        earlier = [record for record in own if record.decision_id < decision_id]
        source = shared if is_frozen else earlier
        audit = audits.get(decision_id)
        outcomes = _seen_outcomes(source, config.seed if condition.shuffle_outcomes else None)
        problem = audit_problem(decision, audit, outcomes, config, candidates)
        if problem is not None:
            problems.append(f"decision {decision_id}: {problem}")
        audit_ok = problem is None and decision_id not in inconsistent
        audits_ok += audit_ok
        steps = _steps(path, decision)
        if decision["phase"] == "calibration":
            calibration.append(_calibration_row(decision, len(calibration), steps))
            continue
        if audit is None:
            raise ValidationError(f"{path}: decision {decision_id} has no audit row to export")
        facts = _AttemptFacts(
            track=track,
            condition=condition.name,
            index=len(attempts),
            steps=steps,
            glossy_slip_before=sum(record.is_glossy_slip for record in [*shared, *earlier]),
            audit_ok=audit_ok,
        )
        # A variant without memory has no evidence source, so there is nothing to recall.
        row = _attempt_row(decision, audit, facts, source if config.uses_memory else [], config)
        attempts.append(row)
        if row.override:
            overrides.append(_override_columns(decision, audit, row))

    if len(measured.write_ms) != len(attempts):
        problems.append(f"{len(measured.write_ms)} write times for {len(attempts)} attempts")
    online = decisions[len(calibration) :]
    timings = [
        TimingRow(track, condition.name, config.seed, i, audits[d["decision_id"]]["latency_ms"], ms)
        for i, (d, ms) in enumerate(zip(online, measured.write_ms, strict=False))
    ]
    run = RunRow(
        track=track,
        condition=condition.name,
        variant=config.variant,
        seed=config.seed,
        run_id=config.run_id,
        config_hash=config.config_hash,  # check_store compared it with the stored one
        decisions=len(decisions),
        audits_ok=audits_ok,
        issues=len(issues),
        database_bytes=path.stat().st_size,
        trajectory_bytes=sum(file.stat().st_size for file in trajectory_files(path)),
        wall_s=measured.wall_s,
        peak_rss_bytes=measured.peak_rss_bytes,
    )
    return _RunExport(attempts, overrides, tuple(calibration), timings, run), problems


@dataclass(frozen=True, slots=True)
class _AttemptFacts:
    """What an attempt's row needs beyond its decision and audit entry."""

    track: Track
    condition: str
    index: int
    steps: int
    glossy_slip_before: int
    audit_ok: bool


def _attempt_row(
    decision: Mapping[str, Any],
    audit: Mapping[str, Any],
    facts: _AttemptFacts,
    source: Sequence[_Record],
    config: MemoryConfig,
) -> AttemptRow:
    scores = json.loads(audit["candidate_scores_json"])
    entries = scores["candidates"]
    counts: Counter[str] = Counter()
    for entry in entries:
        relevant = {
            record.decision_id: record.succeeded
            for record in source
            if (record.family, record.finish) == (entry["action_family"], decision["finish"])
        }
        by_id = {record.decision_id: record for record in source}
        used = [item["decision_id"] for item in entry["evidence"]]
        hits = [relevant[decision_id] for decision_id in used if decision_id in relevant]
        available = Counter(relevant.values())
        most = config.max_evidence_records
        filled = [item["decision_id"] for item in entry["evidence"] if item["hops"] > 0]
        counts["evidence"] += len(used)
        counts["relevant"] += len(hits)
        counts["success_hits"] += sum(hits)
        counts["failure_hits"] += len(hits) - sum(hits)
        counts["success_possible"] += min(available[True], most)
        counts["failure_possible"] += min(available[False], most)
        counts["filled"] += len(filled)
        counts["filled_failures"] += sum(not by_id[i].succeeded for i in filled)
        capped = _weight(entry) >= config.evidence_weight_cap - _TOLERANCE
        counts["capped"] += capped

    return AttemptRow(
        track=facts.track,
        condition=facts.condition,
        variant=config.variant,
        seed=config.seed,
        index=facts.index,
        block_index=decision["block_index"],
        finish=decision["finish"],
        condition_key=_condition_key(decision),
        candidate_id=decision["candidate_id"],
        candidate_family=decision["candidate_family"],
        selector_source=decision["selector_source"],
        override=bool(decision["override"]),
        outcome=decision["outcome"],
        return_value=decision["return_value"],
        steps=facts.steps,
        glossy_slip_before=facts.glossy_slip_before,
        winner_candidate_id=scores["critic"]["winner_candidate_id"],
        fallback_reason=audit["fallback_reason"],
        support=audit["support"],
        margin=audit["margin"],
        evidence_n=counts["evidence"],
        relevant_n=counts["relevant"],
        failure_hits=counts["failure_hits"],
        failure_possible=counts["failure_possible"],
        success_hits=counts["success_hits"],
        success_possible=counts["success_possible"],
        evidence_count=counts["evidence"] / len(entries),
        evidence_weight=math.fsum(_weight(entry) for entry in entries) / len(entries),
        retrieved_weight=math.fsum(_weight(e, filled=False) for e in entries) / len(entries),
        filled_weight=math.fsum(_weight(e, filled=True) for e in entries) / len(entries),
        capped_candidates=counts["capped"],
        filled_n=counts["filled"],
        filled_failures=counts["filled_failures"],
        evidence_key=_digest(
            {e["candidate_id"]: sorted(r["decision_id"] for r in e["evidence"]) for e in entries}
        ),
        audit_ok=facts.audit_ok,
    )


def _weight(entry: Mapping[str, Any], *, filled: bool | None = None) -> float:
    """A candidate's evidence weight: all of it, or only the retrieved or filled part."""
    return math.fsum(
        record["weight"]
        for record in entry["evidence"]
        if filled is None or (record["hops"] > 0) == filled
    )


def _calibration_row(decision: Mapping[str, Any], index: int, steps: int) -> CalibrationRow:
    return CalibrationRow(
        seed=decision["seed"],
        index=index,
        finish=decision["finish"],
        candidate_id=decision["candidate_id"],
        candidate_family=decision["candidate_family"],
        outcome=decision["outcome"],
        return_value=decision["return_value"],
        steps=steps,
        condition_key=_condition_key(decision),
    )


def _override_columns(
    decision: Mapping[str, Any], audit: Mapping[str, Any], row: AttemptRow
) -> dict[str, Any]:
    scores = json.loads(audit["candidate_scores_json"])
    by_id = {entry["candidate_id"]: entry for entry in scores["candidates"]}
    base, selected = by_id[audit["base_candidate_id"]], by_id[decision["candidate_id"]]
    paths = json.loads(audit["graph_paths_json"])[selected["candidate_id"]]
    relations = Counter(path["relation"] for path in paths)

    def evidence_ids(entry: Mapping[str, Any]) -> str:
        return _compact([record["decision_id"] for record in entry["evidence"]])

    return {
        "track": row.track,
        "condition": row.condition,
        "seed": row.seed,
        "index": row.index,
        "decision_id": decision["decision_id"],
        "finish": row.finish,
        "base_candidate_id": base["candidate_id"],
        "selected_candidate_id": selected["candidate_id"],
        "base_final": base["final_score"],
        "selected_final": selected["final_score"],
        "margin": audit["margin"],
        "base_return": base["remembered_return"],
        "base_risk": base["failure_risk"],
        "base_support": base["support"],
        "selected_return": selected["remembered_return"],
        "selected_risk": selected["failure_risk"],
        "selected_support": selected["support"],
        "uncertainty": scores["critic"]["uncertainty"],
        "base_evidence_ids": evidence_ids(base),
        "selected_evidence_ids": evidence_ids(selected),
        "graph_relations": _compact(dict(relations)),
        "outcome": row.outcome,
        "explanation": (
            f"On a {row.finish} cube, memory replaced {_described(base)} with "
            f"{_described(selected)}, a margin of {audit['margin']:.3f}."
        ),
    }


def _described(entry: Mapping[str, Any]) -> str:
    return (
        f"{entry['candidate_id']} (score {decimal(entry['final_score'], 3)}, "
        f"support {decimal(entry['support'], 2)}, "
        f"weighted failure fraction {decimal(entry['failure_risk'], 2)}, "
        f"{entry['retrieved_count']} retrieved and {entry['expanded_count']} filled records)"
    )


def _with_effect(columns: Mapping[str, Any], base_outcome: str) -> OverrideRow:
    succeeded, base_succeeded = columns["outcome"] == SUCCESS_LABEL, base_outcome == SUCCESS_LABEL
    if succeeded == base_succeeded:
        effect = "neutral"
    else:
        effect = "correct" if succeeded else "harmful"
    return OverrideRow(**columns, base_outcome=base_outcome, effect=effect)


def _seen_outcomes(source: Sequence[_Record], shuffle_seed: int | None) -> Outcomes:
    """The outcome of every visible record, as the run's memory saw it."""
    true = {record.decision_id: (record.succeeded, record.return_value) for record in source}
    if shuffle_seed is None:
        return true
    donors = shuffled_donors(shuffle_seed, len(source))
    return {decision_id: true[int(donors[decision_id - 1])] for decision_id in true}


def _condition_key(decision: Mapping[str, Any]) -> str:
    """Equal for two attempts that started from the same cube, pose and physics."""
    content = {name: decision[name] for name in ("finish", *_HIDDEN_COLUMNS)}
    return _digest(content | {"numeric": json.loads(decision["context_json"])["numeric"]})


def _steps(database: Path, decision: Mapping[str, Any]) -> int:
    with np.load(database.parent / decision["trajectory_path"], allow_pickle=False) as stored:
        return len(stored["cube_height_m"])


def _records(decisions: Sequence[Mapping[str, Any]]) -> list[_Record]:
    return [
        _Record(
            decision_id=row["decision_id"],
            finish=row["finish"],
            family=row["candidate_family"],
            outcome=row["outcome"],
            return_value=row["return_value"],
        )
        for row in decisions
    ]


def _frozen_records(settings: EvalSettings) -> list[_Record]:
    runs = frozen_source_runs(settings)
    return _records(
        _select(
            settings.frozen_store_path,
            "SELECT decision_id, finish, candidate_family, outcome, return_value FROM decisions "
            f"WHERE run_id IN ({', '.join('?' * len(runs))}) ORDER BY decision_id",
            *runs,
        )
    )


def _select(database: Path, sql: str, *parameters: object) -> list[dict[str, Any]]:
    uri = f"{database.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(sql, parameters)]


def _compact(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: object) -> str:
    return hashlib.sha256(_compact(value).encode()).hexdigest()[:_KEY_DIGITS]


# --- Checks ---


def audit_problem(
    decision: Mapping[str, Any],
    audit: Mapping[str, Any] | None,
    outcomes: Outcomes,
    config: MemoryConfig,
    candidates: Sequence[Candidate],
) -> str | None:
    """Why the audit entry does not explain the decision, or None if it does.

    The scores and the choice are computed again from the logged evidence weights and `outcomes`,
    which holds every record as the run's memory saw it.
    """
    if audit is None:
        return "the audit row is missing"
    try:
        pairs = _audit_pairs(decision, audit, outcomes, config, candidates)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        return f"the audit cannot be recomputed: {error!r}"
    wrong = [name for name, stored, expected in pairs if not _agree(stored, expected)]
    return f"the audit disagrees with its evidence on {', '.join(wrong)}" if wrong else None


def _audit_pairs(
    decision: Mapping[str, Any],
    audit: Mapping[str, Any],
    outcomes: Outcomes,
    config: MemoryConfig,
    candidates: Sequence[Candidate],
) -> list[tuple[str, object, object]]:
    """Name, stored value and recomputed value of everything the audit claims."""
    scores = json.loads(audit["candidate_scores_json"])
    critic, entries = scores["critic"], {e["candidate_id"]: e for e in scores["candidates"]}
    retrieved = json.loads(audit["retrieved_decision_ids_json"])
    expanded = json.loads(audit["expanded_decision_ids_json"])
    pairs: list[tuple[str, object, object]] = [
        ("candidates", sorted(entries), sorted(c.candidate_id for c in candidates))
    ]
    scored = {}
    for candidate in candidates:
        name = candidate.candidate_id
        entry = entries[name]
        evidence = Evidence(
            tuple(
                EvidenceRecord(
                    decision_id=record["decision_id"],
                    distance=record["distance"],
                    hops=record["hops"],
                    weight=record["weight"],
                    succeeded=outcomes[record["decision_id"]][0],
                    return_value=outcomes[record["decision_id"]][1],
                    paths=(),
                )
                for record in entry["evidence"]
            )
        )
        result = scored[name] = score_candidate(candidate, evidence, config)
        pairs += [
            (f"{name} base_score", entry["base_score"], candidate.base_score),
            (f"{name} base_rank", entry["base_rank"], candidate.base_rank),
            (f"{name} remembered_return", entry["remembered_return"], result.remembered_return),
            (f"{name} failure_risk", entry["failure_risk"], result.failure_risk),
            (f"{name} support", entry["support"], result.support),
            (f"{name} uncertainty", entry["uncertainty"], result.uncertainty),
            (f"{name} final_score", entry["final_score"], result.final_score),
            (f"{name} evidence_count", entry["evidence_count"], len(evidence.records)),
            (f"{name} evidence_weight", entry["evidence_weight"], evidence.total_weight),
            (f"{name} retrieved IDs", tuple(retrieved[name]), evidence.retrieved_ids),
            (f"{name} expanded IDs", tuple(expanded[name]), evidence.expanded_ids),
        ]

    choice = decide(tuple(scored.values()), config)
    reason = None if choice.fallback_reason is None else str(choice.fallback_reason)
    executed = scored[decision["candidate_id"]]
    pairs += [
        ("mode", critic["mode"], config.critic_mode),
        ("base candidate", audit["base_candidate_id"], choice.base_candidate_id),
        ("winner", critic["winner_candidate_id"], choice.winner_candidate_id),
        ("selection", critic["selected_candidate_id"], choice.selected_candidate_id),
        ("critic override", critic["override"], choice.override),
        ("critic reason", critic["fallback_reason"], reason),
        ("reason", audit["fallback_reason"], reason),
        ("critic support", critic["support"], choice.support),
        ("support", audit["support"], choice.support),
        ("critic margin", critic["margin"], choice.margin),
        ("margin", audit["margin"], choice.margin),
        ("uncertainty", critic["uncertainty"], choice.uncertainty),
        ("executed candidate", audit["selected_candidate_id"], decision["candidate_id"]),
        ("executed final_score", decision["final_score"], executed.final_score),
        ("executed evidence weight", audit["evidence_weight_total"], executed.support),
    ]
    source = decision["selector_source"]
    if source in ("base", "memory"):  # the critic's own choice was executed
        pairs += [
            ("executed selection", decision["candidate_id"], choice.selected_candidate_id),
            ("selector_source", source, "memory" if choice.override else "base"),
        ]
    pairs.append(("override", decision["override"], int(source == "memory")))
    return pairs


def _agree(stored: object, expected: object) -> bool:
    if isinstance(stored, float) and isinstance(expected, float):
        return math.isclose(stored, expected, rel_tol=0.0, abs_tol=_TOLERANCE)
    return stored == expected


def export_problems(
    exports: SeedExports, seed: int, settings: EvalSettings, setup: LiftSetup, *, mode: Mode
) -> list[str]:
    """What is missing, unpaired or inconsistent in a seed's exported rows."""
    problems: list[str] = []
    expected_runs = [(track, condition.name) for track, condition in settings.runs]
    if [(run.track, run.condition) for run in exports.runs] != expected_runs:
        return [f"seed {seed}: runs.csv does not hold exactly the {len(expected_runs)} runs"]
    for name, rows in (("attempts", exports.attempts), ("timings", exports.timings)):
        per_run = len(ONLINE_BLOCKS) * settings.attempts_per_block
        wanted = [(*run, seed, index) for run in expected_runs for index in range(per_run)]
        if [(row.track, row.condition, row.seed, row.index) for row in rows] != wanted:
            problems.append(f"seed {seed}: {name}.csv does not hold {per_run} attempts per run")

    families = {candidate.family for candidate in propose(setup.grasp)}
    calibration = ATTEMPTS_PER_CELL * len(FINISHES) * len(families)
    if not any(is_calibrated(condition, track) for track, condition in settings.runs):
        calibration = 0
    if [(row.seed, row.index) for row in exports.calibration] != [
        (seed, index) for index in range(calibration)
    ]:
        problems.append(f"seed {seed}: calibration.csv does not hold {calibration} attempts")

    keys: dict[int, set[str]] = {}
    for row in exports.attempts:
        keys.setdefault(row.index, set()).add(row.condition_key)
    unpaired = sorted(index for index, found in keys.items() if len(found) != 1)
    if unpaired:
        problems.append(f"seed {seed}: attempts {unpaired} differ in condition_key between runs")

    for (track, condition), run in zip(settings.runs, exports.runs, strict=True):
        name = f"seed {seed} {track}/{condition.name}"
        config = condition_config(condition, track, seed, setup, settings, mode=mode)
        if (run.seed, run.variant, run.run_id, run.config_hash) != (
            seed,
            config.variant,
            config.run_id,
            config.config_hash,
        ):
            problems.append(f"{name}: the config hash is not the one the settings give")
        own = [r for r in exports.attempts if (r.track, r.condition) == (track, condition.name)]
        decisions = len(own) + (calibration if is_calibrated(condition, track) else 0)
        if (run.decisions, run.audits_ok, run.issues) != (decisions, decisions, 0):
            problems.append(
                f"{name}: expected {decisions} decisions, all with a complete audit, and got "
                f"{run.decisions} with {run.audits_ok} complete and {run.issues} issues"
            )
        if not all(row.audit_ok for row in own):
            problems.append(f"{name}: an attempt has an incomplete audit")
        listed = [
            r.index for r in exports.overrides if (r.track, r.condition) == (track, condition.name)
        ]
        if listed != [row.index for row in own if row.override]:
            problems.append(f"{name}: overrides.csv does not hold exactly its overrides")
    return problems
