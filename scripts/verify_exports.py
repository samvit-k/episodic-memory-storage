"""Check the published evaluation files against each other, the config and the recorded hashes.

    uv run python scripts/verify_exports.py

It replaces `runner --verify-complete`, which also needs the private development history and the
databases of the runs. Run it from the repository root. Exits with 1 if it finds a problem.
"""

import json
import sys
from pathlib import Path
from typing import Any, Final

from episodic_memory.adapters.lift.regimes import load_lift_setup
from episodic_memory.evaluation.export import file_sha256
from episodic_memory.evaluation.runner import verify_runs
from episodic_memory.evaluation.settings import load_settings

CONFIG: Final = Path("configs/eval_final.toml")
FINAL: Final = Path("artifacts/m6/final")
REHEARSAL: Final = Path("artifacts/m6/rehearsal")
# What fixes the results of a run. The commit differs: it froze the preregistration.
IDENTITY: Final = (
    "config_sha256",
    "frozen_store_sha256",
    "preregistration_sha256",
    "regimes_sha256",
    "source_sha256",
    "versions",
)
NOT_CHECKED: Final = """\
Not checked, because it needs files or history that are not published:
- when the preregistration was written and frozen
- the databases and trajectories that the exports came from
- source_sha256, because pyproject.toml changed after the runs, for packaging"""


def read(path: Path) -> dict[str, Any]:
    content: dict[str, Any] = json.loads(path.read_bytes())
    return content


def main() -> int:
    settings = load_settings(CONFIG)
    setup = load_lift_setup(settings.regimes)
    runs = {FINAL: settings.final_seeds}
    for name in ("main", "replica-1", "replica-2"):
        runs[REHEARSAL / name] = (settings.rehearsal_seed,)

    problems = []
    for directory, seeds in runs.items():
        found = verify_runs(directory, seeds, settings, setup, databases=False)
        problems += [f"{directory}: {problem}" for problem in found]
        print(f"{directory}: {len(seeds)} seeds, {len(found)} problems")

    run, summary = read(FINAL / "run.json"), read(REHEARSAL / "summary.json")
    for path, recorded in (
        (settings.preregistration, run["preregistration_sha256"]),
        (settings.frozen_store_path, run["frozen_store_sha256"]),
        (REHEARSAL / "main" / "run.json", summary["run_sha256"]),
    ):
        if file_sha256(path) != recorded:
            problems.append(f"{path} does not have its recorded hash")
    if summary["passed"] is not True:
        problems.append("the rehearsal did not pass")
    problems += [
        f"the rehearsal ran with another {name}"
        for name in IDENTITY
        if summary["identity"][name] != run[name]
    ]

    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    if not problems:
        print("verified: no problems found")
    print(NOT_CHECKED)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
