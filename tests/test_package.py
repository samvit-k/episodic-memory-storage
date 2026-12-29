"""Checklist 7.2: the package builds, holds only the library, and works without the simulator.

The module builds the distributions once into a temporary directory and never touches dist/.
"""

import functools
import hashlib
import json
import os
import subprocess
import tarfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from email.message import Message
from email.parser import Parser
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "episodic_memory"
UV_TIMEOUT_S = 300


def run_uv(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run uv from the repo root, where the relative UV_CACHE_DIR points, without UV_LOCKED."""
    environment = {name: value for name, value in os.environ.items() if name != "UV_LOCKED"}
    return subprocess.run(
        ["uv", *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=UV_TIMEOUT_S,
    )


def package_files() -> dict[str, bytes]:
    """The source of the package, by path from its parent directory."""
    return {
        path.relative_to(PACKAGE.parent).as_posix(): path.read_bytes()
        for path in PACKAGE.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
    }


def assert_same_files(actual: Mapping[str, bytes], expected: Mapping[str, bytes]) -> None:
    assert sorted(actual) == sorted(expected)
    assert [name for name, content in expected.items() if actual[name] != content] == []


@dataclass(frozen=True)
class Build:
    """One `uv build`. The accessors fail the calling test if the build did not succeed."""

    result: subprocess.CompletedProcess[str]
    directory: Path

    def only(self, pattern: str) -> Path:
        assert self.result.returncode == 0, f"uv build failed:\n{self.result.stderr}"
        found = sorted(self.directory.glob(pattern))
        assert len(found) == 1, f"expected one {pattern}, found {[path.name for path in found]}"
        return found[0]

    def sdist_files(self) -> dict[str, bytes]:
        """Every file of the sdist, by path below its single top directory."""
        files = {}
        with tarfile.open(self.only("*.tar.gz")) as archive:
            for member in archive.getmembers():
                if member.isdir():
                    continue
                stream = archive.extractfile(member)
                assert stream is not None, member.name
                top, _, name = member.name.partition("/")
                assert top == "episodic_memory-0.1.0", member.name
                files[name] = stream.read()
        return files

    def wheel_files(self) -> dict[str, bytes]:
        with zipfile.ZipFile(self.only("*.whl")) as archive:
            return {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}

    def wheel_message(self, name: str) -> Message:
        """METADATA or WHEEL."""
        content = self.wheel_files()[f"episodic_memory-0.1.0.dist-info/{name}"]
        return Parser().parsestr(content.decode())


@pytest.fixture(scope="module")
def build(tmp_path_factory: pytest.TempPathFactory) -> Build:
    directory = tmp_path_factory.mktemp("dist")
    return Build(run_uv("build", "--out-dir", str(directory)), directory)


# --- 1. Build ------------------------------------------------------------------------------------


def test_the_build_makes_one_sdist_and_one_wheel(
    build: Build, capsys: pytest.CaptureFixture[str]
) -> None:
    assert build.only("*.tar.gz").name == "episodic_memory-0.1.0.tar.gz"
    assert build.only("*.whl").name == "episodic_memory-0.1.0-py3-none-any.whl"
    with capsys.disabled():  # the build backend is unpinned, so the gate log must name it
        print(f"\nbuilt with {build.wheel_message('WHEEL')['Generator']}")


# --- 2. Source distribution ----------------------------------------------------------------------


def test_the_sdist_holds_the_package_and_nothing_private(build: Build) -> None:
    files = build.sdist_files()
    package = {
        name.removeprefix("src/"): content
        for name, content in files.items()
        if name.startswith("src/")
    }
    assert_same_files(package, package_files())

    def is_private(name: str) -> bool:
        path = PurePosixPath(name)
        return (
            bool({".pipeline", "artifacts", "docs", "tests"} & set(path.parts))
            or any(part.startswith(".env") for part in path.parts)
            or ".sqlite" in path.name
            or path.suffix in {".db", ".npz"}
        )

    assert [name for name in files if is_private(name)] == []


# --- 3. Wheel content ----------------------------------------------------------------------------


def test_the_wheel_holds_exactly_the_package_source(build: Build) -> None:
    files = build.wheel_files()
    info = "episodic_memory-0.1.0.dist-info/"
    package = {name: content for name, content in files.items() if not name.startswith(info)}
    assert {"episodic_memory/storage/schema.sql", "episodic_memory/py.typed"} <= package.keys()
    assert_same_files(package, package_files())


# --- 4. Metadata ---------------------------------------------------------------------------------


def test_the_metadata_names_the_version_and_the_supported_python(build: Build) -> None:
    metadata = build.wheel_message("METADATA")
    assert metadata["Name"] == "episodic-memory"
    assert metadata["Version"] == "0.1.0"
    python = metadata["Requires-Python"].replace(" ", "")
    assert set(python.split(",")) == {">=3.11", "<3.12"}


def test_the_simulator_is_required_only_by_the_extra(build: Build) -> None:
    declared = build.wheel_message("METADATA").get_all("Requires-Dist") or []
    requirements = [Requirement(line) for line in declared]
    assert [r.name for r in requirements if r.marker is None] == ["numpy"]

    optional = [r for r in requirements if r.marker is not None]
    assert {f"{r.name}{r.specifier}" for r in optional} == {"robosuite==1.5.2", "mujoco==3.3.0"}
    for requirement in optional:
        assert requirement.marker is not None
        assert not requirement.marker.evaluate({"extra": ""}), requirement
        assert requirement.marker.evaluate({"extra": "robosuite"}), requirement


# --- 5. Clean install ----------------------------------------------------------------------------

# Runs in the clean environment with only the public API. Prints one JSON object.
PROBE = """
import hashlib, importlib.util, json, sys
from pathlib import Path

import numpy as np

import episodic_memory
from episodic_memory import (
    Candidate, Context, EpisodicMemory, FeatureGroup, FeatureKind, FeatureSchema, MemoryConfig,
    NumericFeature, Outcome,
)

package = Path(episodic_memory.__file__).resolve().parent
report = {
    "python": list(sys.version_info[:2]),
    "numpy": np.__version__,
    "version": episodic_memory.__version__,
    "package": str(package),
    "schema_sha256": hashlib.sha256((package / "storage" / "schema.sql").read_bytes()).hexdigest(),
    "found": [n for n in ("robosuite", "mujoco") if importlib.util.find_spec(n) is not None],
}

schema = FeatureSchema(
    version="probe-1",
    groups=(
        FeatureGroup("finish", FeatureKind.CATEGORICAL, 2.0, field="finish",
                     values=("matte", "glossy")),
        FeatureGroup("family", FeatureKind.FAMILY, 2.0, values=("fast", "slow")),
        FeatureGroup("motion", FeatureKind.PARAMETER, 1.0,
                     features=(NumericFeature("speed_m", 0.0, 1.0),)),
    ),
    history_length=0,
)
config = MemoryConfig(
    experiment_id="probe", run_id="probe", variant="graph", seed=1, pose_sequence_id="none",
    regime_schedule_id="none", candidate_set_version="probe-1", feature_schema=schema,
    bandwidth=0.5, software_versions={"numpy": np.__version__},
)
context = Context({}, {"finish": "glossy"}, ())
candidates = (
    Candidate("fast", "fast", {"speed_m": 1.0}, 1.0, 1),
    Candidate("slow", "slow", {"speed_m": 0.0}, 0.65, 2),
)


def summary(ranked):
    return {
        "selected": ranked.selected_candidate_id,
        "override": ranked.override,
        "fallback": None if ranked.fallback_reason is None else str(ranked.fallback_reason),
        "support": ranked.support,
        "margin": ranked.margin,
        "as_of": ranked.as_of_decision_id,
        "evidence": sorted(ranked.evidence_ids),
    }


database = Path(sys.argv[1]) / "probe.sqlite"
memory = EpisodicMemory.open(database, config)
report["empty"] = summary(memory.rerank(context, candidates))
report["decision_ids"] = []
for index in range(8):
    executed = candidates[index % 2]
    success = executed.candidate_id == "slow"
    label = "success" if success else "slip_during_lift"
    outcome = Outcome(label, None if success else label, 0.98 if success else -0.12, {
        "max_cube_height_m": 0.06 if success else 0.01, "grasp_established": 1.0,
        "hold_steps": 20 if success else 0,
    })
    report["decision_ids"].append(memory.record(
        memory.rerank(context, candidates), outcome, {"height_m": np.linspace(0.0, 0.06, 4)},
        executed_candidate_id=executed.candidate_id, selector_source="calibration",
    ))
report["before"] = summary(memory.rerank(context, candidates))
del memory
report["reopened"] = summary(EpisodicMemory.open(database, config).rerank(context, candidates))

try:
    import episodic_memory.adapters.lift.env
except ImportError as error:
    report["adapter"] = {"missing": error.name, "message": str(error)}
else:
    report["adapter"] = None
print(json.dumps(report))
"""


@functools.cache
def _probe(wheel: Path, directory: Path) -> subprocess.CompletedProcess[str]:
    script = directory / "probe.py"
    script.write_text(PROBE)
    return run_uv(
        *("run", "--isolated", "--no-project", "--python", "3.11", "--with", "numpy==1.26.4"),
        *("--with", str(wheel), "python", "-I", str(script), str(directory)),
    )


@pytest.fixture(scope="module")
def probe_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("probe")


def clean_report(build: Build, directory: Path) -> dict[str, Any]:
    result = _probe(build.only("*.whl"), directory)
    assert result.returncode == 0, result.stderr
    report: dict[str, Any] = json.loads(result.stdout)
    return report


def test_the_clean_environment_has_the_installed_wheel_and_no_simulator(
    build: Build, probe_directory: Path
) -> None:
    report = clean_report(build, probe_directory)
    assert report["found"] == []
    assert (report["python"], report["numpy"]) == ([3, 11], "1.26.4")
    assert report["version"] == "0.1.0"

    # The project's uv cache, where uv puts throwaway environments, is itself inside the repo.
    # So "outside the repo" means: a site-packages copy, neither the source nor the project .venv.
    package = Path(report["package"])
    assert package.parent.name == "site-packages"
    assert not package.is_relative_to(ROOT / "src")
    assert not package.is_relative_to(ROOT / ".venv")


def test_the_installed_sql_schema_is_the_one_in_the_repo(
    build: Build, probe_directory: Path
) -> None:
    expected = hashlib.sha256((PACKAGE / "storage" / "schema.sql").read_bytes()).hexdigest()
    assert clean_report(build, probe_directory)["schema_sha256"] == expected


def test_the_core_works_without_the_simulator(build: Build, probe_directory: Path) -> None:
    report = clean_report(build, probe_directory)
    empty = report["empty"]
    assert (empty["selected"], empty["override"], empty["as_of"]) == ("fast", False, 0)
    assert (empty["fallback"], empty["support"], empty["evidence"]) == ("low_support", 0.0, [])

    assert report["decision_ids"] == list(range(1, 9))
    before = report["before"]
    # Every stored key equals its query, so each weight is exp(0) = 1: support 4 per family.
    # fast: 1.00 + 0.7 * 0 - 0.9 * 1 = 0.10; slow: 0.65 + 0.7 * 0.98 = 1.336; margin 1.236.
    assert (before["selected"], before["override"], before["fallback"]) == ("slow", True, None)
    assert before["support"] == pytest.approx(4.0)
    assert before["margin"] == pytest.approx(1.236)
    assert before["as_of"] == 8
    assert before["evidence"] == [2, 4, 6, 8]  # slow was executed on every second attempt
    assert report["reopened"] == before


def test_the_lift_adapter_names_the_missing_package(build: Build, probe_directory: Path) -> None:
    adapter = clean_report(build, probe_directory)["adapter"]
    assert adapter is not None, "importing the adapter succeeded without the simulator"
    assert adapter["missing"] in {"mujoco", "robosuite"}
    assert adapter["missing"] in adapter["message"]
