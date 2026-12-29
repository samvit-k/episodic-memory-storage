"""Builds the frozen store and runs the rehearsal and the final evaluation.

    runner --config FILE --build-frozen-store
    runner --config FILE --rehearsal [--replica N]
    runner --config FILE --verify-rehearsal
    runner --config FILE --final [--seeds 3000-3004]
    runner --config FILE --verify-complete [--exports-only]

Run it from the repository root. A finished seed is never run again and nothing is ever deleted.
Progress lines name seeds, conditions and times, never outcomes.

Exit codes: 0 passed, 1 a check failed, 3 refused.
"""

import argparse
import fcntl
import hashlib
import json
import os
import platform
import re
import resource
import shlex
import sqlite3
import subprocess
import sys
import time
import zipfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata
from itertools import count
from pathlib import Path
from typing import Any, Final

from episodic_memory.adapters.lift.regimes import LiftSetup, load_lift_setup
from episodic_memory.adapters.lift.runner import (
    ExecutedAttempt,
    replay_calibration,
    run_condition,
    simulate_calibration,
)
from episodic_memory.core.config import MemoryConfig
from episodic_memory.core.errors import EpisodicMemoryError, ValidationError
from episodic_memory.core.interfaces import EvidenceStore
from episodic_memory.core.memory import EpisodicMemory
from episodic_memory.core.types import (
    EvalMetadata,
    Outcome,
    RankedCandidates,
    SelectorSource,
    Trajectory,
)
from episodic_memory.evaluation import report
from episodic_memory.evaluation.evidence_sources import ShuffledOutcomes
from episodic_memory.evaluation.export import (
    DETERMINISTIC_FILES,
    SCHEMA_VERSION,
    Measured,
    SeedExports,
    database_name,
    export_problems,
    export_seed,
    file_sha256,
    json_bytes,
    overlap,
    read_exports,
    run_times,
    trajectory_files,
)
from episodic_memory.evaluation.metrics import VARIANTS_WITHOUT_MEMORY, percentile
from episodic_memory.evaluation.scheduler import ONLINE_BLOCKS
from episodic_memory.evaluation.settings import (
    ARTIFACTS,
    Condition,
    EvalSettings,
    Mode,
    Track,
    condition_config,
    frozen_source_runs,
    frozen_store_config,
    is_calibrated,
    load_settings,
)
from episodic_memory.policies.calibration import ATTEMPTS_PER_CELL, FINISHES
from episodic_memory.policies.scripted_grasp import propose
from episodic_memory.storage.sqlite_store import SqliteStore, check_store

EXIT_FAILED: Final = 1
EXIT_REFUSED: Final = 3
SELECTION: Final = ARTIFACTS / "bandwidth" / "selection.json"

_REHEARSAL: Final = ARTIFACTS / "rehearsal"
_FINAL: Final = ARTIFACTS / "final"
_REPLICAS: Final = (1, 2)
_MANIFEST: Final = ".pipeline/frozen.sha256"
_STORE_MANIFEST_FIELDS: Final = frozenset(
    {
        "schema_version",
        "command",
        "commit",
        "versions",
        "source_sha256",
        "regimes_sha256",
        "seeds",
        "source_runs",
        "records",
        "records_per_cell",
        "sha256",
    }
)
_COMMITTED: Final = ("src", "configs", "pyproject.toml", "uv.lock")
# The fields of run.json that may differ when a run is resumed.
_PER_INVOCATION: Final = frozenset({"commit", "command", "started_at"})
# What reading a damaged file, export or database can raise.
_DAMAGE: Final = (
    EpisodicMemoryError,
    OSError,
    EOFError,
    sqlite3.Error,
    zipfile.BadZipFile,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
)


class RefusedError(RuntimeError):
    """A precondition of the command does not hold. Nothing was run."""


# --- Provenance ---


def command_line(module: str) -> str:
    """The command as typed, without machine-specific paths to the interpreter."""
    return f"uv run python -m episodic_memory.evaluation.{module} {shlex.join(sys.argv[1:])}"


def software_versions() -> dict[str, str]:
    packages = ("episodic-memory", "numpy", "robosuite", "mujoco")
    return {
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        **{name: metadata.version(name) for name in packages},
        "platform": f"{platform.system()}-{platform.machine()}",
    }


def source_sha256(root: Path) -> str:
    """One hash over the names and contents of every source file that a run depends on."""
    files = [path for path in (root / "src").rglob("*") if path.suffix in (".py", ".sql")]
    if not files:
        raise RefusedError(f"{root} has no sources, so it is not the repository root")
    files += [root / "pyproject.toml", root / "uv.lock"]
    # The format of shasum, sorted by name.
    listed = sorted((path.relative_to(root).as_posix(), _required_sha256(path)) for path in files)
    lines = "".join(f"{sha256}  {name}\n" for name, sha256 in listed)
    return hashlib.sha256(lines.encode()).hexdigest()


def git(root: Path, *arguments: str) -> bytes:
    """The output of a git command.

    Raises:
        RefusedError: if git fails.
    """
    done = subprocess.run(["git", *arguments], cwd=root, capture_output=True)
    if done.returncode != 0:
        raise RefusedError(f"git {shlex.join(arguments)}: {done.stderr.decode().strip()}")
    return done.stdout


def current_commit(root: Path) -> str:
    return git(root, "rev-parse", "HEAD").decode().strip()


def run_identity(root: Path, settings: EvalSettings) -> dict[str, Any]:
    """What fixes the results of a run: code, versions, config, regimes and frozen store.

    Raises:
        RefusedError: if a file is missing, or the config changed after it was loaded.
    """
    config_sha256 = _required_sha256(root / settings.path)
    if config_sha256 != settings.sha256:
        raise RefusedError(f"{settings.path} changed after it was loaded")
    return {
        "schema_version": SCHEMA_VERSION,
        "commit": current_commit(root),
        "versions": software_versions(),
        "config_sha256": config_sha256,
        "preregistration_sha256": _required_sha256(root / settings.preregistration),
        "regimes_sha256": _required_sha256(root / settings.regimes),
        "frozen_store_sha256": _required_sha256(root / settings.frozen_store_path),
        "source_sha256": source_sha256(root),
    }


def require_final_ready(root: Path, settings: EvalSettings) -> None:
    """Check that everything a final run depends on is frozen, committed and rehearsed.

    Raises:
        RefusedError: names the first condition that does not hold.
    """
    _require_inputs(root, settings)
    manifest = git(root, "show", f"HEAD:{_MANIFEST}").decode().splitlines()
    for path in (settings.path, settings.preregistration, settings.regimes):
        name = _repository_name(root, path)
        content = root / path
        sha256 = _required_sha256(content)
        if git(root, "show", f"HEAD:{name}") != content.read_bytes():
            raise RefusedError(f"{name} differs from HEAD")
        if f"{sha256}  {name}" not in manifest:
            raise RefusedError(f"{name} is not frozen in the committed {_MANIFEST}")
    changed = git(root, "status", "--porcelain", "--untracked-files=all", "--", *_COMMITTED)
    if changed:
        raise RefusedError(f"uncommitted changes:\n{changed.decode().rstrip()}")

    summary = read_json(root / _REHEARSAL / "summary.json")
    if summary.get("passed") is not True:
        raise RefusedError("the rehearsal did not pass")
    if summary.get("run_sha256") != _required_sha256(root / _REHEARSAL / "main" / "run.json"):
        raise RefusedError("the rehearsal that passed is not the one in rehearsal/main")
    different = _identity_differences(summary.get("identity"), run_identity(root, settings))
    if different:
        raise RefusedError(f"the rehearsal ran with another {', '.join(different)}")


def _require_inputs(root: Path, settings: EvalSettings) -> None:
    """The selected bandwidth and the frozen store must be in the config and match their files."""
    if settings.bandwidth is None or settings.selection_sha256 is None:
        raise RefusedError(f"{settings.path} has no bandwidth value yet")
    if settings.frozen_store_sha256 is None:
        raise RefusedError(f"{settings.path} has no frozen store hash yet")
    if _required_sha256(root / SELECTION) != settings.selection_sha256:
        raise RefusedError(f"{SELECTION} does not have the hash in {settings.path}")
    if read_json(root / SELECTION).get("selected") != settings.bandwidth:
        raise RefusedError(f"{SELECTION} selected another bandwidth than {settings.bandwidth}")
    if _required_sha256(root / settings.frozen_store_path) != settings.frozen_store_sha256:
        raise RefusedError(
            f"{settings.frozen_store_path} does not have the hash in {settings.path}"
        )
    path = _store_manifest(settings)
    manifest = read_json(root / path)
    missing = sorted(_STORE_MANIFEST_FIELDS - manifest.keys())
    if missing:
        raise RefusedError(f"{path} lacks {', '.join(missing)}")
    if manifest["records"] != settings.frozen_store_records:
        raise RefusedError(
            f"{path} has {manifest['records']} records, not {settings.frozen_store_records}"
        )
    if manifest["sha256"] != settings.frozen_store_sha256:
        raise RefusedError(f"{path} describes a store with another hash")
    held = len(trajectory_files(root / settings.frozen_store_path))
    if held != settings.frozen_store_records:
        raise RefusedError(
            f"{settings.frozen_store_path} has {held} trajectory files, "
            f"not {settings.frozen_store_records}"
        )


def _store_manifest(settings: EvalSettings) -> Path:
    return settings.frozen_store_path.with_name("manifest.json")


def _identity_differences(recorded: object, identity: Mapping[str, Any]) -> list[str]:
    if not isinstance(recorded, dict):
        return ["identity"]
    return [
        name
        for name, value in identity.items()
        if name not in _PER_INVOCATION and recorded.get(name) != value
    ]


def _required_sha256(path: Path) -> str:
    try:
        return file_sha256(path)
    except OSError as error:
        raise RefusedError(f"cannot read {path}: {error}") from error


def read_json(path: Path) -> dict[str, Any]:
    try:
        content = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise RefusedError(f"cannot read {path}: {error}") from error
    if not isinstance(content, dict):
        raise RefusedError(f"{path} must hold a JSON object")
    return content


def _repository_name(root: Path, path: Path) -> str:
    try:
        return (root / path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise RefusedError(f"{path} is outside the repository") from error


def _now() -> str:
    return datetime.now(UTC).isoformat()


# --- Frozen store ---


def build_frozen_store(settings: EvalSettings, setup: LiftSetup) -> None:
    """Calibrate every frozen-store seed into one file, one run per seed, and describe it.

    Raises:
        RefusedError: if the store or a part of it exists.
        RuntimeError: if the finished store is inconsistent or lacks records.
    """
    path = settings.frozen_store_path
    manifest = _store_manifest(settings)
    for existing in (path, path.with_name(f"{path.name}_trajectories"), manifest):
        if existing.exists():
            raise RefusedError(f"{existing} exists; the frozen store is built once")
    root = Path.cwd()
    provenance = {"commit": current_commit(root), "versions": software_versions()}
    sources = source_sha256(root)
    path.parent.mkdir(parents=True, exist_ok=True)

    candidates = propose(setup.grasp)
    for seed in settings.frozen_store_seeds:
        started = time.perf_counter()
        calibration = simulate_calibration(seed, setup)
        config = frozen_store_config(seed, setup)
        store = SqliteStore(path, config)
        try:
            replay_calibration(EpisodicMemory(store, config), calibration, candidates)
            store.finish_run()
        finally:
            store.close()
        _progress(f"frozen store seed {seed}", started)

    cells = _check_frozen_store(settings, setup)
    sha256 = file_sha256(path)
    manifest.write_bytes(
        json_bytes(
            {
                "schema_version": SCHEMA_VERSION,
                "command": command_line("runner"),
                **provenance,
                "source_sha256": sources,
                "regimes_sha256": setup.sha256,
                "seeds": list(settings.frozen_store_seeds),
                "source_runs": list(frozen_source_runs(settings)),
                "records": sum(cells.values()),
                "records_per_cell": cells,
                "sha256": sha256,
            }
        )
    )
    print(f'{path} is complete. Add to [frozen_store] in {settings.path}: sha256 = "{sha256}"')


def _check_frozen_store(settings: EvalSettings, setup: LiftSetup) -> dict[str, int]:
    """The number of records per finish and family, after checking them and the whole store."""
    path = settings.frozen_store_path
    problems = [
        f"seed {seed}: {issue}"
        for seed in settings.frozen_store_seeds
        for issue in check_store(path, frozen_store_config(seed, setup))
    ]
    with _read_only(path) as connection:
        rows = connection.execute(
            "SELECT decision_id, finish, candidate_family FROM decisions ORDER BY decision_id"
        ).fetchall()
    if [row[0] for row in rows] != list(range(1, settings.frozen_store_records + 1)):
        problems.append(f"the decision IDs are not 1 to {settings.frozen_store_records}")
    counts = Counter((finish, family) for _, finish, family in rows)
    families = dict.fromkeys(candidate.family for candidate in propose(setup.grasp))
    cells = {f"{f}/{family}": counts[f, family] for f in FINISHES for family in families}
    expected = ATTEMPTS_PER_CELL * len(settings.frozen_store_seeds)
    problems += [f"{name} has {n} of {expected}" for name, n in cells.items() if n != expected]
    if problems:
        raise RuntimeError("the frozen store is not usable:\n" + "\n".join(problems))
    return cells


@contextmanager
def _read_only(path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        yield connection
    finally:
        connection.close()


# --- One seed ---


class TimedMemory(EpisodicMemory):
    """A memory that notes how long each `record` took."""

    def __init__(
        self,
        store: SqliteStore,
        config: MemoryConfig,
        *,
        evidence_store: EvidenceStore | None = None,
    ) -> None:
        super().__init__(store, config, evidence_store=evidence_store)
        self.write_ms: list[float] = []

    def record(
        self,
        ranked: RankedCandidates,
        outcome: Outcome,
        trajectory: Trajectory,
        *,
        executed_candidate_id: str | None = None,
        selector_source: SelectorSource | str | None = None,
        eval_metadata: EvalMetadata | None = None,
    ) -> int:
        started = time.perf_counter()
        decision_id = super().record(
            ranked,
            outcome,
            trajectory,
            executed_candidate_id=executed_candidate_id,
            selector_source=selector_source,
            eval_metadata=eval_metadata,
        )
        self.write_ms.append((time.perf_counter() - started) * 1000.0)
        return decision_id


def run_seed(
    directory: Path, seed: int, settings: EvalSettings, setup: LiftSetup, *, mode: Mode
) -> None:
    """Run every condition of one seed into `directory/seed-N`, which appears once complete.

    An unfinished directory of an earlier, interrupted run is renamed and kept.

    Raises:
        RefusedError: if the run has no run.json, another process holds the seed, or it is done.
        RuntimeError: if the frozen store changed, or an export or audit is incomplete.
    """
    run_file = directory / "run.json"
    if not run_file.exists():
        raise RefusedError(f"{run_file} is missing, so the seed would have no identity")
    finished, partial = directory / f"seed-{seed}", directory / f"seed-{seed}.partial"
    with _seed_lock(directory, seed):
        if finished.exists():
            raise RefusedError(f"{finished} exists; a finished seed is never run again")
        if partial.exists():
            _set_aside_interrupted(partial, seed)
        started, started_at = time.perf_counter(), _now()
        (partial / "db").mkdir(parents=True)
        calibration = simulate_calibration(seed, setup)
        _progress(f"seed {seed} calibration", started)

        measured: dict[tuple[str, str], Measured] = {}
        hashes: list[str] = []  # of the frozen store, before and after the frozen runs
        for track, condition in settings.runs:
            if track == "frozen" and not hashes:
                hashes.append(_checked_store_sha256(settings))
            measured[track, condition.name] = _run_one(
                partial, track, condition, seed, calibration, settings, setup, mode
            )
        if hashes:
            hashes.append(_checked_store_sha256(settings))

        exports, problems = export_seed(partial, seed, settings, setup, measured, mode=mode)
        problems += export_problems(exports, seed, settings, setup, mode=mode)
        if problems:
            raise RuntimeError(f"seed {seed} is not usable:\n" + "\n".join(problems))
        files = exports.files()
        for name, content in files.items():
            (partial / name).write_bytes(content)
        (partial / "seed.json").write_bytes(
            json_bytes(
                {
                    "schema_version": SCHEMA_VERSION,
                    "seed": seed,
                    "run_sha256": file_sha256(run_file),
                    "files": {name: file_sha256(partial / name) for name in files},
                    "databases": {
                        path.name: file_sha256(path)
                        for path in _databases(partial / "db", settings)
                    },
                    "frozen_store_sha256": (
                        {"before": hashes[0], "after": hashes[1]} if hashes else None
                    ),
                    "frozen_store_bytes": _store_bytes(settings) if hashes else None,
                    "command": command_line("runner"),
                    "started_at": started_at,
                    "finished_at": _now(),
                    "wall_s": time.perf_counter() - started,
                }
            )
        )
        partial.rename(finished)
        _progress(f"seed {seed} complete", started)


def _run_one(
    directory: Path,
    track: Track,
    condition: Condition,
    seed: int,
    calibration: Sequence[ExecutedAttempt],
    settings: EvalSettings,
    setup: LiftSetup,
    mode: Mode,
) -> Measured:
    """Run one condition into its own database, and close every store it opened."""
    started = time.perf_counter()
    stores: list[SqliteStore] = []
    memories: list[TimedMemory] = []

    def open_memory(path: Path, config: MemoryConfig) -> EpisodicMemory:
        own = SqliteStore(path, config, memory_mode=track)
        stores.append(own)
        source: EvidenceStore | None = None
        if track == "frozen":
            shared = SqliteStore(
                settings.frozen_store_path, config, source_runs=frozen_source_runs(settings)
            )
            stores.append(shared)
            source = shared
        if condition.shuffle_outcomes:
            source = ShuffledOutcomes(source or own, seed)
        memories.append(TimedMemory(own, config, evidence_store=source))
        return memories[0]

    try:
        run_condition(
            directory / "db" / database_name(track, condition),
            condition_config(condition, track, seed, setup, settings, mode=mode),
            setup,
            calibration if is_calibrated(condition, track) else (),
            attempts_per_block=settings.attempts_per_block,
            open_memory=open_memory,
        )
        stores[0].finish_run()
    finally:
        for store in stores:
            store.close()
    _progress(f"seed {seed} {track}/{condition.name}", started)
    online = len(ONLINE_BLOCKS) * settings.attempts_per_block
    return Measured(
        write_ms=tuple(memories[0].write_ms[-online:]),
        wall_s=time.perf_counter() - started,
        peak_rss_bytes=_peak_rss_bytes(),
    )


def _checked_store_sha256(settings: EvalSettings) -> str:
    sha256 = file_sha256(settings.frozen_store_path)
    if sha256 != settings.frozen_store_sha256:
        raise RuntimeError(f"{settings.frozen_store_path} changed: its hash is now {sha256}")
    return sha256


def _store_bytes(settings: EvalSettings) -> int:
    """The size of the shared store: database plus trajectories."""
    path = settings.frozen_store_path
    return sum(file.stat().st_size for file in (path, *trajectory_files(path)))


def _databases(directory: Path, settings: EvalSettings) -> list[Path]:
    return [directory / database_name(track, condition) for track, condition in settings.runs]


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # Linux counts in KiB


def _progress(step: str, started: float) -> None:
    print(f"{step}: {time.perf_counter() - started:.1f} s", flush=True)


@contextmanager
def _seed_lock(directory: Path, seed: int) -> Iterator[None]:
    """Hold the seed for this process. The system releases it if the process dies."""
    with (directory / f".seed-{seed}.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RefusedError(f"another process is running seed {seed}") from error
        yield


def _set_aside_interrupted(partial: Path, seed: int) -> None:
    # Written first, so that the renamed directory always explains itself and survives in git.
    (partial / "interrupted.json").write_bytes(
        json_bytes({"schema_version": SCHEMA_VERSION, "seed": seed, "set_aside_at": _now()})
    )
    kept = _set_aside(partial, f"seed-{seed}.interrupted")
    print(f"seed {seed} was interrupted before; kept as {kept.name}, restarting", flush=True)


def _set_aside(path: Path, label: str) -> Path:
    """Rename a directory to the first free `label-K` and return its new path."""
    target = next(
        candidate
        for candidate in (path.with_name(f"{label}-{k}") for k in count(1))
        if not candidate.exists()
    )
    path.rename(target)
    return target


# --- A run of several seeds ---


def run_seeds(
    root: Path,
    directory: Path,
    seeds: Sequence[int],
    settings: EvalSettings,
    setup: LiftSetup,
    *,
    mode: Mode,
) -> None:
    """Run the seeds that `directory` lacks, under one identity that is recorded first.

    Raises:
        RefusedError: if every seed is complete, the inputs do not match the config, the
            directory belongs to a run with another identity or lost its run.json, or a final
            seed that was committed is gone.
        RuntimeError: if a seed's exports are not usable.
    """
    if all((directory / f"seed-{seed}").exists() for seed in seeds):
        raise RefusedError(f"already complete: {directory} holds every requested seed")
    _require_inputs(root, settings)
    if setup.sha256 != _required_sha256(root / settings.regimes):
        raise RefusedError(f"{settings.regimes} is not the file that the setup was loaded from")
    _start_or_resume(root, directory, run_identity(root, settings) | {"mode": mode})
    if mode == "final":
        for seed in seeds:
            record = directory / f"seed-{seed}" / "seed.json"
            if not record.exists() and _is_in_history(root, record):
                raise RefusedError(
                    f"seed {seed} was finished before: {record} is missing, "
                    "but git history contains it"
                )
    for seed in seeds:
        if (directory / f"seed-{seed}").exists():
            print(f"seed {seed} is complete, skipped", flush=True)
        else:
            run_seed(directory, seed, settings, setup, mode=mode)


def _start_or_resume(root: Path, directory: Path, identity: Mapping[str, Any]) -> None:
    run_file = directory / "run.json"
    if not run_file.exists():
        # A rehearsal may be repeated, so only the final runs are one-shot.
        if identity["mode"] == "final" and _is_in_history(root, run_file):
            raise RefusedError(f"{run_file} is missing, but git history contains it")
        if directory.exists() and any(directory.glob("seed-*")):
            raise RefusedError(f"{directory} holds seeds but no run.json")
        directory.mkdir(parents=True, exist_ok=True)
        content = {
            "command": command_line("runner"),
            **identity,
            "started_at": _now(),
        }
        temporary = directory / f".run.json.{os.getpid()}.tmp"
        temporary.write_bytes(json_bytes(content))
        try:
            # Unlike a rename, a link never replaces the file of a process that was faster.
            os.link(temporary, run_file)
        except FileExistsError:
            pass  # compared below
        finally:
            temporary.unlink()
    different = _identity_differences(read_json(run_file), identity)
    if different:
        raise RefusedError(f"{run_file} was started with another {', '.join(different)}")


def _is_in_history(root: Path, path: Path) -> bool:
    if not path.resolve().is_relative_to(root.resolve()):
        return False
    name = _repository_name(root, path)
    return bool(git(root, "log", "--all", "--full-history", "--format=%H", "--", name).strip())


# --- Verification ---


def verify_runs(
    directory: Path,
    seeds: Sequence[int],
    settings: EvalSettings,
    setup: LiftSetup,
    *,
    databases: bool,
) -> list[str]:
    """Every problem in a finished run: seeds, files, hashes, configs, pairing and audits.

    With `databases`, also checks every store and rebuilds every export from it.
    """
    try:
        run = read_json(directory / "run.json")
    except RefusedError as error:
        return [str(error)]
    mode = run.get("mode")
    if mode not in ("rehearsal", "final"):
        return [f"{directory / 'run.json'} has mode {mode!r}"]
    problems = [
        f"run.json has another {name} than expected"
        for name, expected in (
            ("schema_version", SCHEMA_VERSION),
            ("config_sha256", settings.sha256),
            ("regimes_sha256", setup.sha256),
            ("frozen_store_sha256", settings.frozen_store_sha256),
        )
        if run.get(name) != expected
    ]
    found = {
        int(match[1])
        for path in directory.iterdir()
        if (match := re.fullmatch(r"seed-(\d+)", path.name))
    }
    problems += [f"seed {seed} is missing" for seed in sorted(set(seeds) - found)]
    problems += [f"seed {seed} was not asked for" for seed in sorted(found - set(seeds))]
    problems += [f"{path.name} is unfinished" for path in sorted(directory.glob("seed-*.partial"))]
    run_sha256 = file_sha256(directory / "run.json")
    for seed in sorted(set(seeds) & found):
        try:
            problems += _seed_problems(
                directory / f"seed-{seed}",
                seed,
                run_sha256,
                settings,
                setup,
                mode=mode,
                databases=databases,
            )
        except (RefusedError, *_DAMAGE) as error:
            problems.append(f"seed {seed} cannot be checked: {error!r}")
    return problems


def _seed_problems(
    directory: Path,
    seed: int,
    run_sha256: str,
    settings: EvalSettings,
    setup: LiftSetup,
    *,
    mode: Mode,
    databases: bool,
) -> list[str]:
    record = read_json(directory / "seed.json")
    run_times(record)
    problems = []
    if (record["seed"], record["run_sha256"]) != (seed, run_sha256):
        problems.append(f"seed {seed}: seed.json belongs to another seed or run")
    has_frozen = any(track == "frozen" for track, _ in settings.runs)
    expected_store = settings.frozen_store_sha256 if has_frozen else None
    store = record["frozen_store_sha256"] or {"before": None, "after": None}
    if (store["before"], store["after"]) != (expected_store, expected_store):
        problems.append(f"seed {seed}: the frozen store had another hash during the runs")

    paths = {path.name: path for path in _databases(directory / "db", settings)}
    if list(record["databases"]) != list(paths):
        problems.append(f"seed {seed}: seed.json does not list exactly the {len(paths)} databases")
    exports = read_exports(directory)
    if list(record["files"]) != list(exports.files()):
        problems.append(f"seed {seed}: seed.json does not list exactly the export files")
    hashes = {name: (directory / name, sha256) for name, sha256 in record["files"].items()}
    if databases:
        hashes |= {
            name: (paths[name], sha256)
            for name, sha256 in record["databases"].items()
            if name in paths
        }
    problems += [
        f"seed {seed}: {name} does not have its recorded hash"
        for name, (path, sha256) in hashes.items()
        if file_sha256(path) != sha256
    ]
    problems += export_problems(exports, seed, settings, setup, mode=mode)
    if databases:
        problems += _rebuild_problems(directory, seed, exports, settings, setup, mode=mode)
    return problems


def _rebuild_problems(
    directory: Path,
    seed: int,
    exports: SeedExports,
    settings: EvalSettings,
    setup: LiftSetup,
    *,
    mode: Mode,
) -> list[str]:
    """Build the exports again. The three measured values are taken from the files."""
    measured = {
        (run.track, run.condition): Measured(
            write_ms=tuple(
                timing.write_ms
                for timing in exports.timings
                if (timing.track, timing.condition) == (run.track, run.condition)
            ),
            wall_s=run.wall_s,
            peak_rss_bytes=run.peak_rss_bytes,
        )
        for run in exports.runs
    }
    rebuilt, problems = export_seed(directory, seed, settings, setup, measured, mode=mode)
    return [f"seed {seed} {problem}" for problem in problems] + [
        f"seed {seed}: {name} is not what the databases give"
        for name, content in rebuilt.files().items()
        if content != (directory / name).read_bytes()
    ]


def _freeze_problems(root: Path, settings: EvalSettings) -> list[str]:
    """What the final run.json does not prove about the freeze and the rehearsal.

    The rehearsal is compared by recorded values, because the sources may change after the runs.
    """
    run = read_json(root / _FINAL / "run.json")
    problems = []
    if run.get("mode") != "final":
        problems.append(f"the final run.json has mode {run.get('mode')!r}, not 'final'")
    if run.get("preregistration_sha256") != _required_sha256(root / settings.preregistration):
        problems.append(f"the final runs used another version of {settings.preregistration}")

    commit = run.get("commit")
    committed: str | None = None
    if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40,64}", commit):
        try:
            committed = git(root, "show", f"{commit}:{_MANIFEST}").decode()
        except RefusedError as error:
            problems.append(f"the manifest at the commit of the final runs is unknown: {error}")
    else:
        problems.append(f"the final run.json has no valid commit: {commit!r}")
    manifest = root / _MANIFEST
    current = manifest.read_text() if manifest.exists() else ""
    for path in (settings.path, settings.preregistration, settings.regimes):
        name, sha256 = _repository_name(root, path), _required_sha256(root / path)
        if _frozen_hashes(current, name) != {sha256}:
            problems.append(f"{_MANIFEST} has no matching entry for {name}")
        if committed is not None and _frozen_hashes(committed, name) != {sha256}:
            problems.append(f"{name} was not frozen as it is now at commit {commit}")

    summary = read_json(root / _REHEARSAL / "summary.json")
    if summary.get("passed") is not True:
        problems.append("the rehearsal did not pass")
    rehearsed = summary.get("identity")
    names = {*run, *(rehearsed if isinstance(rehearsed, dict) else ())} - {"mode"}
    different = _identity_differences(rehearsed, {name: run.get(name) for name in sorted(names)})
    if different:
        problems.append(f"the rehearsal ran with another {', '.join(different)}")
    return problems


def _frozen_hashes(manifest: str, name: str) -> set[str]:
    """Every hash that a manifest in the format of shasum has for a file."""
    return {line[:64] for line in manifest.splitlines() if line[64:] == f"  {name}"}


def _store_problems(settings: EvalSettings) -> list[str]:
    path = settings.frozen_store_path
    if _required_sha256(path) == settings.frozen_store_sha256:
        return []
    return [f"{path} does not have the hash in {settings.path}"]


# --- Rehearsal ---


def _withdraw_pass(root: Path, reason: str) -> bytes:
    """Replace rehearsal/summary.json by one that has not passed, and return its content."""
    content = json_bytes(
        {
            "schema_version": SCHEMA_VERSION,
            "passed": False,
            "problems": [f"not verified: {reason} at {_now()}"],
        }
    )
    _write_summary(root, content)
    return content


def _write_summary(root: Path, content: bytes) -> None:
    path = root / _REHEARSAL / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".summary.json.{os.getpid()}.tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def _rehearse(root: Path, settings: EvalSettings, setup: LiftSetup, replica: int | None) -> int:
    main_directory = root / _REHEARSAL / "main"
    seed = settings.rehearsal_seed
    name = "main" if replica is None else f"replica-{replica}"
    directory = root / _REHEARSAL / name
    _withdraw_pass(root, f"{name} started")
    if replica is not None and not (main_directory / f"seed-{seed}").exists():
        raise RefusedError("run the rehearsal before its replicas")
    _require_inputs(root, settings)
    if directory.exists():
        with _seed_lock(directory, seed):  # not while another process is writing it
            kept = _set_aside(directory, f"{name}.superseded")
        print(f"kept the earlier {name} as {kept.name}", flush=True)
    run_seeds(root, directory, [seed], settings, setup, mode="rehearsal")
    if replica is None:
        return 0
    different = _replica_differences(main_directory, directory, seed)
    print(f"{name}: {'differs in ' + ', '.join(different) if different else 'identical to main'}")
    return EXIT_FAILED if different else 0


def _replica_differences(main_directory: Path, replica: Path, seed: int) -> list[str]:
    first, second = main_directory / f"seed-{seed}", replica / f"seed-{seed}"
    return [
        name
        for name in DETERMINISTIC_FILES
        if (first / name).read_bytes() != (second / name).read_bytes()
    ]


def _verify_rehearsal(root: Path, settings: EvalSettings, setup: LiftSetup) -> list[str]:
    """Check the rehearsal and its replicas, and write rehearsal/summary.json."""
    withdrawn = _withdraw_pass(root, "a verification started")
    base, seed = root / _REHEARSAL, settings.rehearsal_seed
    main_directory = base / "main"
    if not (main_directory / f"seed-{seed}").exists():
        raise RefusedError("there is no finished rehearsal")
    run = read_json(main_directory / "run.json")
    problems = verify_runs(main_directory, [seed], settings, setup, databases=True)
    equal: dict[str, bool] = {}
    replicas: list[SeedExports] = []
    records: dict[str, dict[str, Any]] = {}
    for number in _REPLICAS:
        name = f"replica-{number}"
        replica = base / name
        if not (replica / f"seed-{seed}").exists():
            problems.append(f"{name} is missing")
            continue
        found = verify_runs(replica, [seed], settings, setup, databases=True)
        problems += [f"{name}: {problem}" for problem in found]
        different = _identity_differences(read_json(replica / "run.json"), run)
        problems += [f"{name} ran with another {field}" for field in different]
        files = _replica_differences(main_directory, replica, seed)
        problems += [f"{name} differs from main in {file}" for file in files]
        equal[name] = not files
        replicas.append(read_exports(replica / f"seed-{seed}"))
        records[name] = read_json(replica / f"seed-{seed}" / "seed.json")
    if not problems:
        report.render_report(report.build_summary(main_directory, settings))

    exports = read_exports(main_directory / f"seed-{seed}")
    wall_s = read_json(main_directory / f"seed-{seed}" / "seed.json")["wall_s"]
    size = sum(path.stat().st_size for path in main_directory.rglob("*") if path.is_file())
    steps = sum(row.steps for row in exports.calibration)
    steps += sum(row.steps for row in exports.attempts)
    # Known only if both replicas are sound and have usable times.
    overlapped = None if problems else overlap(*records.values())
    unusable = [] if problems else [n for n, r in records.items() if run_times(r) is None]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "passed": not problems,
        "problems": problems,
        "identity": {name: run[name] for name in run if name not in ("command", "mode")},
        "run_sha256": file_sha256(main_directory / "run.json"),
        "seed": seed,
        "attempts": len(exports.calibration) + len(exports.attempts),
        "wall_s": wall_s,
        "seconds_per_run": {f"{r.track}/{r.condition}": r.wall_s for r in exports.runs},
        "control_steps_per_s": steps / wall_s,
        "peak_rss_bytes": max(row.peak_rss_bytes for row in exports.runs),
        "bytes": size,
        "latency_serial": _latency([exports]),
        "replicas_overlapped": overlapped,
        "replicas_with_unusable_times": unusable,
        "latency_concurrent": _latency(replicas) if overlapped else None,
        "latency_replicas_apart": _latency(replicas) if overlapped is False else None,
        "replicas_equal": equal,
        "projection": {
            "seeds": len(settings.final_seeds),
            "wall_s": len(settings.final_seeds) * wall_s,
            "bytes": len(settings.final_seeds) * size,
        },
    }
    if (base / "summary.json").read_bytes() != withdrawn:
        raise RefusedError("a rehearsal, replica or verification started during this one")
    _write_summary(root, json_bytes(summary))
    print(json_bytes(summary).decode(), end="")
    return problems


def _latency(exports: Sequence[SeedExports]) -> dict[str, float] | None:
    """Percentiles over the online attempts of every variant that uses memory."""
    memory = {
        (run.track, run.condition)
        for export in exports
        for run in export.runs
        if run.variant not in VARIANTS_WITHOUT_MEMORY
    }
    timings = [t for e in exports for t in e.timings if (t.track, t.condition) in memory]
    if not timings:
        return None
    rerank, write = [t.latency_ms for t in timings], [t.write_ms for t in timings]
    return {
        "rerank_p50_ms": percentile(rerank, 50),
        "rerank_p95_ms": percentile(rerank, 95),
        "write_p50_ms": percentile(write, 50),
        "write_p95_ms": percentile(write, 95),
    }


# --- Command line ---


def parse_seeds(text: str, allowed: Sequence[int]) -> list[int]:
    """Seeds from "3000-3004" or "3000".

    Raises:
        RefusedError: if the text is not a range, or names a seed outside `allowed`.
    """
    match = re.fullmatch(r"(\d+)(?:-(\d+))?", text)
    if match is None:
        raise RefusedError(f"seeds must look like 3000-3004, got {text!r}")
    first = int(match[1])
    seeds = list(range(first, int(match[2] or first) + 1))
    unknown = [seed for seed in seeds if seed not in allowed]
    if not seeds or unknown:
        raise RefusedError(f"{text!r} is not a range of final seeds")
    return seeds


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="episodic_memory.evaluation.runner")
    parser.add_argument("--config", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build-frozen-store", action="store_true")
    action.add_argument("--rehearsal", action="store_true")
    action.add_argument("--verify-rehearsal", action="store_true")
    action.add_argument("--final", action="store_true")
    action.add_argument("--verify-complete", action="store_true")
    parser.add_argument("--replica", type=int, choices=_REPLICAS)
    parser.add_argument("--seeds", help="a range of final seeds, such as 3000-3004")
    parser.add_argument("--exports-only", action="store_true")
    options = parser.parse_args(arguments)
    if options.replica is not None and not options.rehearsal:
        parser.error("--replica needs --rehearsal")
    if options.seeds is not None and not options.final:
        parser.error("--seeds needs --final")
    if options.exports_only and not options.verify_complete:
        parser.error("--exports-only needs --verify-complete")
    try:
        return _run(options)
    except RefusedError as error:
        print(f"refused: {error}", file=sys.stderr)
        return EXIT_REFUSED


def _run(options: argparse.Namespace) -> int:
    root = Path.cwd()
    try:
        settings = load_settings(options.config)
        setup = load_lift_setup(settings.regimes)
    except (OSError, ValidationError) as error:
        raise RefusedError(str(error)) from error

    if options.build_frozen_store:
        build_frozen_store(settings, setup)
        return 0
    if options.rehearsal:
        return _rehearse(root, settings, setup, options.replica)
    if options.final:
        seeds = list(settings.final_seeds)
        if options.seeds is not None:
            seeds = parse_seeds(options.seeds, settings.final_seeds)
        require_final_ready(root, settings)
        run_seeds(root, root / _FINAL, seeds, settings, setup, mode="final")
        return 0
    if options.verify_rehearsal:
        problems = _verify_rehearsal(root, settings, setup)
    else:
        if options.exports_only:
            print("databases are not checked: --exports-only")
        problems = verify_runs(
            root / _FINAL,
            settings.final_seeds,
            settings,
            setup,
            databases=not options.exports_only,
        )
        try:
            problems += _freeze_problems(root, settings)
            if not options.exports_only:
                problems += _store_problems(settings)
        except (RefusedError, OSError, ValueError) as error:
            problems.append(str(error))
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    if not problems:
        print("verified: no problems found")
    return EXIT_FAILED if problems else 0


if __name__ == "__main__":
    sys.exit(main())
