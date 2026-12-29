"""Shared by the M3 sweep and gate: trials, trial log, selection rule and run-once checks.

A trial is one attempt through the production reset, executor and label code. Everything the
scripts report is computed from the trial CSV on disk, both after a run and with `--verify`.
"""

import csv
import fcntl
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import time
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import numpy as np

from episodic_memory.adapters.lift import env as env_module
from episodic_memory.adapters.lift import executor as executor_module
from episodic_memory.adapters.lift import outcome as outcome_module
from episodic_memory.adapters.lift import physics as physics_module
from episodic_memory.adapters.lift.env import CubePose, LiftEnv, make_lift_env
from episodic_memory.adapters.lift.executor import ATTEMPT_STEP_LIMIT, execute
from episodic_memory.adapters.lift.outcome import OutcomeLabel, label_attempt
from episodic_memory.adapters.lift.physics import (
    MATTE_SLIDING_FRICTION,
    PhysicsRegime,
    matte_regime,
    reset_attempt,
)
from episodic_memory.policies import scripted_grasp as grasp_module
from episodic_memory.policies.scripted_grasp import (
    CANDIDATE_SET_VERSION,
    GraspCandidate,
    GraspSetting,
    propose,
)

ROOT: Final = Path(__file__).resolve().parents[2]
ARTIFACTS: Final = ROOT / "artifacts" / "m3"
REGIMES: Final = "configs/regimes.toml"
MANIFEST: Final = ".pipeline/frozen.sha256"
COMMITTED_DIRS: Final = ("src", "configs", ".pipeline/measure")

EXIT_FAILED: Final = 1
EXIT_REFUSED: Final = 3

STANDARD: Final = "standard_0"
CAUTIOUS: Final = "cautious_0"
POSE_RANGES: Final = {
    "x_m": (-0.03, 0.03),
    "y_m": (-0.03, 0.03),
    "yaw_rad": (-math.pi / 4, math.pi / 4),
}
# Decision 7. Exact, so that counts on a threshold are judged without rounding.
THRESHOLDS: Final = {
    "matte_standard_success_min": Fraction(4, 5),
    "glossy_standard_success_max": Fraction(2, 5),
    "glossy_standard_slip_share_above": Fraction(1, 2),
    "glossy_cautious_success_min": Fraction(7, 10),
    "matte_cautious_success_min": Fraction(4, 5),
}
SELECTION: Final = {
    "rule": "largest worst-case slack",
    "ties": ["lower mass", "higher friction", "setting order A, B, C"],
}
WILSON_Z: Final = 1.959964

TRIAL_FIELDS: Final = (
    "trial_key",
    "seed",
    "finish",
    "mass_kg",
    "sliding_friction",
    "setting",
    "candidate_id",
    "label",
    "end_reason",
    "grasp_established",
    "steps",
    "return_value",
    "max_cube_height_m",
    "hold_steps",
    "final_phase",
    "cube_x_m",
    "cube_y_m",
    "cube_yaw_rad",
    "half_x_m",
    "half_y_m",
    "half_z_m",
    "wall_s",
)
_PRODUCTION: Final[tuple[ModuleType, ...]] = (
    env_module,
    physics_module,
    executor_module,
    outcome_module,
    grasp_module,
)

Row = dict[str, str]


class RefusedError(RuntimeError):
    """A precondition of the run does not hold, or its recorded data cannot be used."""


# Trials


@dataclass(frozen=True, slots=True)
class Trial:
    """One attempt. A `mass_kg` of None is the matte regime with the compiled mass."""

    seed: int
    mass_kg: float | None
    sliding_friction: float
    setting: GraspSetting
    candidate_id: str

    @property
    def finish(self) -> str:
        return "matte" if self.mass_kg is None else "glossy"

    @property
    def key(self) -> str:
        mass = "default" if self.mass_kg is None else self.mass_kg
        return (
            f"{self.seed}/{self.finish}/{mass}/{self.sliding_friction}"
            f"/{self.setting.name}/{self.candidate_id}"
        )


def matte_trial(seed: int, setting: GraspSetting, candidate_id: str) -> Trial:
    return Trial(seed, None, MATTE_SLIDING_FRICTION, setting, candidate_id)


def sample_pose(seed: int) -> CubePose:
    """The cube pose of a trial seed, the same in every cell."""
    rng = np.random.default_rng([seed, 1])
    x, y, yaw = (float(rng.uniform(low, high)) for low, high in POSE_RANGES.values())
    return CubePose(x, y, yaw)


def candidate(setting: GraspSetting, candidate_id: str) -> GraspCandidate:
    return {c.candidate_id: c for c in propose(setting)}[candidate_id]


def run_trial(env: LiftEnv, trial: Trial) -> dict[str, Any]:
    """Run one attempt in the environment of the trial's seed and return its CSV row."""
    cube = env.hidden_cube
    if trial.mass_kg is None:
        regime = matte_regime(cube)
    else:
        regime = PhysicsRegime(trial.mass_kg, trial.sliding_friction)
    pose = sample_pose(trial.seed)
    params = candidate(trial.setting, trial.candidate_id).params

    start = time.perf_counter()
    trajectory = execute(env, reset_attempt(env, regime, pose), params)
    wall_s = time.perf_counter() - start

    outcome = label_attempt(trajectory)
    return {
        "trial_key": trial.key,
        "seed": trial.seed,
        "finish": trial.finish,
        "mass_kg": regime.mass_kg,
        "sliding_friction": regime.sliding_friction,
        "setting": trial.setting.name,
        "candidate_id": trial.candidate_id,
        "label": outcome.label.value,
        "end_reason": trajectory.end_reason.value,
        "grasp_established": outcome.grasp_established,
        "steps": outcome.steps,
        "return_value": outcome.return_value,
        "max_cube_height_m": outcome.max_cube_height_m,
        "hold_steps": outcome.hold_steps,
        "final_phase": trajectory.final_phase.value,
        "cube_x_m": pose.x,
        "cube_y_m": pose.y,
        "cube_yaw_rad": pose.yaw,
        "half_x_m": cube.half_size_m[0],
        "half_y_m": cube.half_size_m[1],
        "half_z_m": cube.half_size_m[2],
        "wall_s": wall_s,
    }


def run_trials(trials: Sequence[Trial], log: "TrialLog") -> None:
    """Run the trials that the log lacks. Prints progress only, never outcomes."""
    start, done = time.perf_counter(), len(log.finished)
    print(f"{done} of {len(trials)} trials already recorded", flush=True)
    for seed, group in groupby(trials, key=lambda trial: trial.seed):
        pending = [trial for trial in group if trial.key not in log.finished]
        if not pending:
            continue
        env = make_lift_env(seed)
        try:
            for trial in pending:
                log.append(run_trial(env, trial))
        finally:
            env.close()
        done += len(pending)
        elapsed = time.perf_counter() - start
        print(f"seed {seed} done, {done}/{len(trials)} trials, {elapsed:.0f} s", flush=True)


# Trial log


class TrialLog:
    """Append-only trial CSV with a metadata file that identifies the run.

    The metadata is written before the first trial. Opening the log again with the same metadata
    resumes it: `finished` holds the recorded keys, and a last line cut off by a crash is removed.

    Raises:
        RefusedError: if the metadata differs, or the CSV has no metadata or invalid content.
    """

    def __init__(
        self, csv_path: Path, meta_path: Path, meta: dict[str, Any], fieldnames: Sequence[str]
    ) -> None:
        self._path = csv_path
        self._fieldnames = tuple(fieldnames)
        content = csv_path.read_bytes() if csv_path.exists() else b""
        if meta_path.exists():
            if load_json(meta_path) != json.loads(json.dumps(meta)):
                raise RefusedError(f"{meta_path} belongs to a run with other metadata")
        elif content:
            raise RefusedError(f"{csv_path} has no metadata file {meta_path}")
        else:
            write_text(meta_path, json_text(meta))

        complete = content[: content.rfind(b"\n") + 1]
        rows = _parse_rows(complete, self._fieldnames, csv_path) if complete else []
        self.finished: set[str] = {row["trial_key"] for row in rows}
        if len(complete) < len(content):
            os.truncate(csv_path, len(complete))
        if not complete:
            self._write(self._fieldnames)

    def append(self, row: Mapping[str, Any]) -> None:
        """Record one finished trial. It is on disk when this returns.

        Raises:
            ValueError: if the trial is already recorded or its columns are wrong.
        """
        if set(row) != set(self._fieldnames):
            raise ValueError(f"row must have exactly the columns {self._fieldnames}")
        key = row["trial_key"]
        if key in self.finished:
            raise ValueError(f"trial {key} is already recorded")
        self._write([row[name] for name in self._fieldnames])
        self.finished.add(key)

    def _write(self, values: Sequence[Any]) -> None:
        line = io.StringIO()
        csv.writer(line, lineterminator="\n").writerow(values)
        text = line.getvalue()
        # A line break inside a value would defeat the recovery of a torn last line.
        if text.count("\n") != 1 or "\r" in text:
            raise ValueError("values must not contain line breaks")
        with self._path.open("ab") as file:
            file.write(text.encode())
            file.flush()
            os.fsync(file.fileno())


def _parse_rows(content: bytes, fieldnames: Sequence[str], path: Path) -> list[Row]:
    lines = list(csv.reader(io.StringIO(content.decode(), newline="")))
    if not lines or lines[0] != list(fieldnames):
        raise RefusedError(f"{path} does not have the expected columns")
    if any(len(line) != len(fieldnames) for line in lines):
        raise RefusedError(f"{path} has a row with missing or extra columns")
    rows = [dict(zip(fieldnames, line, strict=True)) for line in lines[1:]]
    if len({row["trial_key"] for row in rows}) != len(rows):
        raise RefusedError(f"{path} records a trial more than once")
    return rows


def load_rows(path: Path, trials: Sequence[Trial]) -> list[Row]:
    """Rows of a finished run.

    Raises:
        RefusedError: unless the file holds exactly these trials with valid values.
    """
    content = _read(path)
    if not content.endswith(b"\n"):
        raise RefusedError(f"{path} ends in an incomplete line")
    rows = _parse_rows(content, TRIAL_FIELDS, path)
    expected = {trial.key: trial for trial in trials}
    if {row["trial_key"] for row in rows} != set(expected):
        raise RefusedError(f"{path} does not hold exactly the {len(expected)} declared trials")
    for row in rows:
        try:
            _check_row(row, expected[row["trial_key"]])
        except ValueError as error:
            raise RefusedError(f"{path}, trial {row['trial_key']}: {error}") from error
    return rows


def _check_row(row: Row, trial: Trial) -> None:
    """Raise ValueError if a row's columns contradict its trial or cannot be summarised."""
    pose = sample_pose(trial.seed)
    declared: dict[str, object] = {
        "seed": trial.seed,
        "finish": trial.finish,
        "sliding_friction": trial.sliding_friction,
        "setting": trial.setting.name,
        "candidate_id": trial.candidate_id,
        "cube_x_m": pose.x,
        "cube_y_m": pose.y,
        "cube_yaw_rad": pose.yaw,
    }
    if trial.mass_kg is not None:
        declared["mass_kg"] = trial.mass_kg
    for name, value in declared.items():
        if row[name] != str(value):
            raise ValueError(f"{name} is {row[name]}, declared {value}")
    OutcomeLabel(row["label"])
    if not 1 <= int(row["steps"]) <= ATTEMPT_STEP_LIMIT:
        raise ValueError(f"steps is {row['steps']}")
    if not math.isfinite(float(row["return_value"])):
        raise ValueError(f"return_value is {row['return_value']}")
    if not 0 < float(row["wall_s"]) < math.inf:
        raise ValueError(f"wall_s is {row['wall_s']}")


# Summaries and selection


@dataclass(frozen=True, slots=True)
class CellSummary:
    n: int
    successes: int
    slips: int
    mean_steps: float
    mean_return: float


@dataclass(frozen=True, slots=True)
class Combo:
    """One glossy regime and grasp setting with the four cells that judge it."""

    mass_kg: float
    sliding_friction: float
    setting: str
    matte_standard: CellSummary
    matte_cautious: CellSummary
    glossy_standard: CellSummary
    glossy_cautious: CellSummary


def summarise(rows: Sequence[Row]) -> CellSummary:
    labels = [row["label"] for row in rows]
    return CellSummary(
        n=len(rows),
        successes=labels.count(OutcomeLabel.SUCCESS),
        slips=labels.count(OutcomeLabel.SLIP_DURING_LIFT),
        mean_steps=math.fsum(int(row["steps"]) for row in rows) / len(rows),
        mean_return=math.fsum(float(row["return_value"]) for row in rows) / len(rows),
    )


def success_rate(cell: CellSummary) -> Fraction:
    return Fraction(cell.successes, cell.n)


def slip_share(cell: CellSummary) -> Fraction:
    """Slips as a share of failures, or 0 without failures."""
    failures = cell.n - cell.successes
    return Fraction(cell.slips, failures) if failures else Fraction(0)


def slower_or_lower_return(cautious: CellSummary, standard: CellSummary) -> bool:
    return cautious.mean_steps > standard.mean_steps or cautious.mean_return < standard.mean_return


def wilson95(successes: int, n: int) -> tuple[float, float]:
    """Wilson score interval at 95% confidence."""
    p, z2 = successes / n, WILSON_Z**2
    centre = p + z2 / (2 * n)
    half = WILSON_Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    scale = 1 + z2 / n
    return (centre - half) / scale, (centre + half) / scale


def slack(combo: Combo) -> Fraction | None:
    """The smallest margin over the Decision 7 rates, or None if glossy standard never fails."""
    if combo.glossy_standard.successes == combo.glossy_standard.n:
        return None
    limit = THRESHOLDS
    return min(
        success_rate(combo.matte_standard) - limit["matte_standard_success_min"],
        limit["glossy_standard_success_max"] - success_rate(combo.glossy_standard),
        slip_share(combo.glossy_standard) - limit["glossy_standard_slip_share_above"],
        success_rate(combo.glossy_cautious) - limit["glossy_cautious_success_min"],
        success_rate(combo.matte_cautious) - limit["matte_cautious_success_min"],
    )


def qualifies(combo: Combo) -> bool:
    """Whether the combo meets every Decision 7 criterion."""
    margin = slack(combo)
    return (
        margin is not None
        and margin >= 0
        and slip_share(combo.glossy_standard) > THRESHOLDS["glossy_standard_slip_share_above"]
        and slower_or_lower_return(combo.matte_cautious, combo.matte_standard)
    )


def select(combos: Sequence[Combo]) -> Combo | None:
    """The qualifying combo with the most slack, by the declared tie-breaks, or None."""

    def order(combo: Combo) -> tuple[Fraction, float, float, str]:
        margin = slack(combo)
        assert margin is not None  # a qualifying combo has a margin
        return -margin, combo.mass_kg, -combo.sliding_friction, combo.setting

    return min(filter(qualifies, combos), key=order, default=None)


def timing(rows: Sequence[Row]) -> dict[str, float]:
    """Wall time of reset and execution over all trials, and control steps per second of it."""
    wall_s = math.fsum(float(row["wall_s"]) for row in rows)
    steps = sum(int(row["steps"]) for row in rows)
    return {"trial_wall_s": wall_s, "steps_per_second": steps / wall_s}


# Sweep declaration and what follows from its CSV


@dataclass(frozen=True, slots=True)
class Sweep:
    """The declared sweep. `path` is relative to the repository."""

    path: str
    sha256: str
    declared: dict[str, Any]
    settings: tuple[GraspSetting, ...]

    def trials(self) -> list[Trial]:
        """Every trial, grouped by seed because the seed fixes the environment."""
        glossy = self.declared["glossy"]
        regimes = [(None, MATTE_SLIDING_FRICTION)] + [
            (mass, friction)
            for mass in glossy["mass_kg"]
            for friction in glossy["sliding_friction"]
        ]
        return [
            Trial(seed, mass, friction, setting, candidate_id)
            for seed in self.declared["seeds"]
            for mass, friction in regimes
            for setting in self.settings
            for candidate_id in (STANDARD, CAUTIOUS)
        ]


def load_sweep(path: str) -> Sweep:
    """Read the declaration.

    Raises:
        RefusedError: if it declares anything other than what this code and the policy do.
    """
    content = _read(ROOT / path)
    declared = tomllib.loads(content.decode())
    settings = tuple(GraspSetting(**entry) for entry in declared["grasp_setting"])
    checks: dict[str, tuple[object, object]] = {
        "schema_version": (declared["schema_version"], 1),
        "candidate_set_version": (declared["candidate_set_version"], CANDIDATE_SET_VERSION),
        "candidates": (declared["candidates"], [STANDARD, CAUTIOUS]),
        "pose": (declared["pose"], {name: list(limits) for name, limits in POSE_RANGES.items()}),
        "matte": (
            declared["matte"],
            {"mass": "compiled_default", "sliding_friction": MATTE_SLIDING_FRICTION},
        ),
        "thresholds": (
            {name: Fraction(str(value)) for name, value in declared["thresholds"].items()},
            THRESHOLDS,
        ),
        "selection": (declared["selection"], SELECTION),
    }
    for setting in settings:
        for candidate_id in (STANDARD, CAUTIOUS):
            params = asdict(candidate(setting, candidate_id).params)
            common = {name: params[name] for name in declared["common"]}
            checks[f"common, {setting.name} {candidate_id}"] = (declared["common"], common)
    for name, (stated, actual) in checks.items():
        if stated != actual:
            raise RefusedError(f"{path} declares {name} = {stated}, the code uses {actual}")
    return Sweep(path, hashlib.sha256(content).hexdigest(), declared, settings)


def sweep_combos(sweep: Sweep, rows: Sequence[Row]) -> list[Combo]:
    by_key = {row["trial_key"]: row for row in rows}

    def cell(
        mass: float | None, friction: float, setting: GraspSetting, candidate_id: str
    ) -> CellSummary:
        trials = [
            Trial(seed, mass, friction, setting, candidate_id) for seed in sweep.declared["seeds"]
        ]
        return summarise([by_key[trial.key] for trial in trials])

    glossy = sweep.declared["glossy"]
    return [
        Combo(
            mass_kg=mass,
            sliding_friction=friction,
            setting=setting.name,
            matte_standard=cell(None, MATTE_SLIDING_FRICTION, setting, STANDARD),
            matte_cautious=cell(None, MATTE_SLIDING_FRICTION, setting, CAUTIOUS),
            glossy_standard=cell(mass, friction, setting, STANDARD),
            glossy_cautious=cell(mass, friction, setting, CAUTIOUS),
        )
        for mass in glossy["mass_kg"]
        for friction in glossy["sliding_friction"]
        for setting in sweep.settings
    ]


def regimes_text(sweep: Sweep, csv_sha256: str, chosen: Combo) -> str:
    """The regimes.toml that freezes the selected combo."""
    setting = next(s for s in sweep.settings if s.name == chosen.setting)
    return f"""\
# Selected by m3_sweep.py. Hidden physics: policies must not read this file.
schema_version = 1
sweep_config_sha256 = "{sweep.sha256}"
sweep_csv_sha256 = "{csv_sha256}"

[matte]
mass = "compiled_default"
sliding_friction = {MATTE_SLIDING_FRICTION}

[glossy]
mass_kg = {chosen.mass_kg}
sliding_friction = {chosen.sliding_friction}

[grasp]
name = "{setting.name}"
standard_lift_speed_m = {setting.standard_lift_speed_m}
standard_dwell_steps = {setting.standard_dwell_steps}
cautious_lift_speed_m = {setting.cautious_lift_speed_m}
cautious_dwell_steps = {setting.cautious_dwell_steps}

[selection]
trials_per_cell = {chosen.matte_standard.n}
matte_standard_successes = {chosen.matte_standard.successes}
matte_cautious_successes = {chosen.matte_cautious.successes}
glossy_standard_successes = {chosen.glossy_standard.successes}
glossy_standard_slips = {chosen.glossy_standard.slips}
glossy_cautious_successes = {chosen.glossy_cautious.successes}
slack = "{slack(chosen)}"
"""


# Run-once, commit and freeze checks


def require_not_run(path: Path) -> None:
    """Raise RefusedError if the result exists or was ever committed, even if deleted since."""
    name = path.relative_to(ROOT).as_posix()
    if path.exists():
        raise RefusedError(f"{name} exists; this runs once")
    if _git(ROOT, "log", "--full-history", "--format=%H", "--", name):
        raise RefusedError(f"{name} was committed before; this runs once")


def require_committed_and_frozen(root: Path, path: str) -> None:
    """Raise RefusedError unless HEAD holds this content and a manifest entry that matches it."""
    content = _read(root / path)
    if _git(root, "show", f"HEAD:./{path}") != content:
        raise RefusedError(f"{path} differs from HEAD")
    manifest = _git(root, "show", f"HEAD:./{MANIFEST}").decode()
    digests = {line[:64] for line in manifest.splitlines() if line[66:] == path}
    if not digests:
        raise RefusedError(f"{path} is not frozen in the committed {MANIFEST}")
    if digests != {hashlib.sha256(content).hexdigest()}:
        raise RefusedError(f"{path} changed after it was frozen")


def require_clean_sources() -> None:
    """Raise RefusedError if anything under the source directories differs from HEAD."""
    changed = _git(ROOT, "status", "--porcelain", "--untracked-files=all", "--", *COMMITTED_DIRS)
    if changed:
        raise RefusedError(f"these differ from HEAD:\n{changed.decode().rstrip()}")


def run_identity(script: str) -> dict[str, Any]:
    """What a run's metadata records about the code and packages behind it."""
    # relative_to raises if the package was imported from outside this repository.
    names = [str(module.__file__) for module in _PRODUCTION] + [__file__, script]
    paths = [Path(name).resolve().relative_to(ROOT) for name in names]
    return {
        "commit": _git(ROOT, "rev-parse", "HEAD").decode().strip(),
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "mujoco", "robosuite")},
            "platform": f"{platform.system()}-{platform.machine()}",
        },
        "source_sha256": {path.as_posix(): sha256(ROOT / path) for path in paths},
    }


@contextmanager
def exclusive(path: Path) -> Iterator[None]:
    """Hold an advisory lock on an existing file, so that two processes cannot share a run."""
    with path.open("rb") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RefusedError(f"another run holds {path}") from error
        yield


def _git(root: Path, *arguments: str) -> bytes:
    # Without optional locks, git status does not rewrite the index.
    command = ["git", "--no-optional-locks", "-C", str(root), *arguments]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        message = result.stderr.decode(errors="replace").strip()
        raise RefusedError(f"git {arguments[0]} failed: {message}")
    return result.stdout


# Files


def sha256(path: Path) -> str:
    return hashlib.sha256(_read(path)).hexdigest()


def load_json(path: Path) -> Any:
    try:
        return json.loads(_read(path))
    except ValueError as error:
        raise RefusedError(f"{path} is not valid JSON") from error


def json_text(value: Any) -> str:
    return json.dumps(value, indent=1, allow_nan=False) + "\n"


def write_text(path: Path, text: str) -> None:
    """Write a file that appears only once it is complete."""
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def disagreements(expected: Mapping[Path, str]) -> list[str]:
    """Files that are missing or differ from the text recomputed for them."""
    return [
        f"{path} {'disagrees with the trials' if path.exists() else 'is missing'}"
        for path, text in expected.items()
        if not path.exists() or path.read_bytes() != text.encode()
    ]


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise RefusedError(f"cannot read {path}: {error.strerror}") from error
