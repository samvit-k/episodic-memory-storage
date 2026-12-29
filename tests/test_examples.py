"""Checklist 7.1: the demo, the custom proposer and the README's checkable claims.

The demo runs here on `FakeLift`; the gate runs the real one. The examples are loaded by path
inside the tests, so a missing one fails its own tests and not the collection.
"""

import ast
import functools
import importlib.util
import json
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from lift_helpers import FAMILIES, REGIMES, ROOT, VARIANTS, FakeLift, slippery
from memory_helpers import file_hashes, rows

import episodic_memory
from episodic_memory import EpisodicMemory, ValidationError
from episodic_memory.adapters.lift.outcome import OutcomeLabel
from episodic_memory.adapters.lift.regimes import load_lift_setup
from episodic_memory.adapters.lift.runner import make_run_config
from episodic_memory.storage.sqlite_store import ConsistencyIssue, check_store

DEMO_CONFIG = ROOT / "configs" / "demo.toml"
CUSTOM_POLICY = ROOT / "examples" / "custom_policy.py"
CALIBRATION, ONLINE = 64, 12  # 4 families x 2 finishes x 8; 4 blocks x 3 attempts


@functools.cache
def load_example(name: str) -> ModuleType:
    path = ROOT / "examples" / f"{name}.py"
    assert path.is_file(), f"examples/{name}.py does not exist"
    spec = importlib.util.spec_from_file_location(f"example_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


# --- Demo ----------------------------------------------------------------------------------------


def demo_values(output: Path, **changes: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "demo-test",
        "regimes": str(REGIMES),
        "output": str(output),
        "seed": 1061,
        "attempts_per_block": 3,
        "variants": ["base", "graph"],
        "bandwidth": 0.25,
    }
    return values | changes


def write_config(path: Path, values: dict[str, Any]) -> Path:
    # JSON strings, numbers and string lists are valid TOML values.
    path.write_text("".join(f"{key} = {json.dumps(value)}\n" for key, value in values.items()))
    return path


@pytest.fixture
def output(tmp_path: Path) -> Path:
    return tmp_path / "demo-output"


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLift:
    """Glossy grasps slip unless the lift is slow. Also keeps a missed refusal from simulating."""
    return FakeLift(monkeypatch)


def run_directories(output: Path) -> list[Path]:
    return sorted(output.iterdir()) if output.exists() else []


def only_run(output: Path) -> Path:
    (directory,) = run_directories(output)
    return directory


def decisions(directory: Path, variant: str, phase: str) -> list[dict[str, Any]]:
    return rows(
        directory / f"{variant}.sqlite",
        "SELECT * FROM decisions WHERE phase = ? ORDER BY decision_id",
        [phase],
    )


def store_issues(
    directory: Path, variant: str, values: dict[str, Any]
) -> tuple[ConsistencyIssue, ...]:
    config = make_run_config(
        variant,
        values["seed"],
        load_lift_setup(REGIMES),
        experiment_id=values["experiment_id"],
        bandwidth=None if variant in ("base", "finish_rule") else values["bandwidth"],
        attempts_per_block=values["attempts_per_block"],
    )
    return check_store(directory / f"{variant}.sqlite", config)


def successes(directory: Path, variant: str) -> int:
    return sum(row["outcome"] == "success" for row in decisions(directory, variant, "online"))


# 1. The shipped config


def test_the_demo_config_uses_a_tuning_seed_and_the_evaluated_bandwidth() -> None:
    demo = load_example("lift_demo")
    settings = demo.load_demo(DEMO_CONFIG)
    evaluation = tomllib.loads((ROOT / "configs" / "eval_final.toml").read_text())
    assert 1000 <= settings.seed <= 1099
    assert settings.bandwidth == evaluation["bandwidth"]["value"]

    # The rest of the file, from the M7 specification. Paths count from the repo root.
    assert (settings.experiment_id, settings.seed) == ("lift-demo", 1061)
    assert settings.attempts_per_block == 3
    assert settings.variants == ("base", "graph")
    assert ROOT / settings.regimes == REGIMES
    assert ROOT / settings.output == ROOT / "artifacts" / "demo"


# 2. Refusals


def assert_refused(
    config: Path, output: Path, fake: FakeLift, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit code 1, one line on stderr, nothing simulated, and no file made or changed."""
    demo = load_example("lift_demo")
    output.mkdir()
    (output / "earlier.txt").write_text("an earlier run")
    before = sorted(output.parent.rglob("*")), file_hashes(output.parent)
    capsys.readouterr()

    assert demo.main(["--config", str(config)]) == 1
    message = capsys.readouterr().err
    assert len(message.splitlines()) == 1 and message.strip(), message
    assert (sorted(output.parent.rglob("*")), file_hashes(output.parent)) == before
    assert fake.events == []


@pytest.mark.parametrize("key", sorted(demo_values(Path("unused"))))
def test_a_missing_key_is_refused(
    key: str, tmp_path: Path, output: Path, fake: FakeLift, capsys: pytest.CaptureFixture[str]
) -> None:
    values = demo_values(output)
    del values[key]
    config = write_config(tmp_path / "demo.toml", values)
    with pytest.raises(ValidationError):
        load_example("lift_demo").load_demo(config)
    assert_refused(config, output, fake, capsys)


@pytest.mark.parametrize(
    "changes",
    [
        {"extra": 1},
        {"schema_version": 2},
        {"variants": []},
        {"variants": ["graph", "graph"]},
        {"variants": ["base", "neo4j"]},
        {"seed": 999},
        {"seed": 1100},
        {"seed": 2000},
        {"seed": 3000},
    ],
    ids=str,
)
def test_an_invalid_config_is_refused(
    changes: dict[str, Any],
    tmp_path: Path,
    output: Path,
    fake: FakeLift,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = write_config(tmp_path / "demo.toml", demo_values(output, **changes))
    with pytest.raises(ValidationError):
        load_example("lift_demo").load_demo(config)
    assert_refused(config, output, fake, capsys)


@pytest.mark.parametrize(
    "changes",
    [{"attempts_per_block": 0}, {"bandwidth": -0.25}, {"regimes": "no-such-file.toml"}],
    ids=str,
)
def test_a_config_that_cannot_run_is_refused_before_any_file_is_made(
    changes: dict[str, Any],
    tmp_path: Path,
    output: Path,
    fake: FakeLift,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Section 1: a bad config creates no file. Which function refuses these is left open."""
    config = write_config(tmp_path / "demo.toml", demo_values(output, **changes))
    assert_refused(config, output, fake, capsys)


def test_a_file_that_is_not_toml_is_refused(
    tmp_path: Path, output: Path, fake: FakeLift, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "demo.toml"
    config.write_text("seed = = 1061\n")
    with pytest.raises(ValidationError):
        load_example("lift_demo").load_demo(config)
    assert_refused(config, output, fake, capsys)


def test_a_missing_file_is_refused(
    tmp_path: Path, output: Path, fake: FakeLift, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "missing.toml"
    with pytest.raises(OSError):
        load_example("lift_demo").load_demo(config)
    assert_refused(config, output, fake, capsys)


@pytest.mark.parametrize("seed", [1000, 1099])
def test_the_outermost_tuning_seeds_are_accepted(seed: int, tmp_path: Path, output: Path) -> None:
    config = write_config(tmp_path / "demo.toml", demo_values(output, seed=seed))
    assert load_example("lift_demo").load_demo(config).seed == seed
    assert not output.exists()


# 3. Repeated runs


def test_a_second_run_leaves_the_first_one_unchanged(
    tmp_path: Path, output: Path, fake: FakeLift
) -> None:
    demo = load_example("lift_demo")
    settings = demo.load_demo(write_config(tmp_path / "demo.toml", demo_values(output)))
    first = demo.run_demo(settings)
    files = file_hashes(first)
    assert {"base.sqlite", "graph.sqlite"} <= files.keys()

    second = demo.run_demo(settings)
    assert first != second
    assert run_directories(output) == sorted([first, second])
    assert file_hashes(first) == files
    assert {"base.sqlite", "graph.sqlite"} <= file_hashes(second).keys()


# 4. and 5. What a run writes


def test_a_run_of_every_variant_is_complete_and_consistent(
    tmp_path: Path, output: Path, fake: FakeLift
) -> None:
    values = demo_values(output, variants=list(VARIANTS))
    config = write_config(tmp_path / "demo.toml", values)
    assert load_example("lift_demo").main(["--config", str(config)]) == 0
    run = only_run(output)
    assert {path.stem for path in run.glob("*.sqlite")} == set(VARIANTS)

    calibrations = []
    for variant in VARIANTS:
        calibration = decisions(run, variant, "calibration")
        online = decisions(run, variant, "online")
        assert (len(calibration), len(online)) == (CALIBRATION, ONLINE), variant
        assert [row["finish"] for row in online] == (["matte"] * 3 + ["glossy"] * 3) * 2
        assert {row["seed"] for row in calibration + online} == {1061}
        assert store_issues(run, variant, values) == (), variant
        shared = ("candidate_id", "context_json", "outcome", "return_value")
        calibrations.append([tuple(row[name] for name in shared) for row in calibration])
    assert all(calibration == calibrations[0] for calibration in calibrations)
    assert len({outcome for _, _, outcome, _ in calibrations[0]}) == 2  # successes and slips

    # Calibration is simulated once and replayed: 64 + 5 * 12 = 124 executions, not 5 * 76 = 380.
    assert fake.count("execute") == CALIBRATION + len(VARIANTS) * ONLINE


def test_git_ignores_everything_the_demo_writes(
    tmp_path: Path, output: Path, fake: FakeLift
) -> None:
    config = write_config(tmp_path / "demo.toml", demo_values(output))
    assert load_example("lift_demo").main(["--config", str(config)]) == 0
    written = [f"artifacts/demo/{name}" for name in file_hashes(output)]
    # Two databases, and one trajectory for each of 2 * (64 + 12) = 152 decisions.
    assert sum(name.endswith(".npz") for name in written) == 152
    ignored = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=ROOT,
        input="\n".join(written),
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert sorted(set(written) - set(ignored)) == []


# 6. Exit codes


def test_a_store_with_a_missing_trajectory_gives_exit_code_1(
    tmp_path: Path, output: Path, fake: FakeLift, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The damage is real, so this holds however the demo calls `check_store`."""
    record = EpisodicMemory.record
    removed: list[Path] = []

    def record_then_lose_a_file(memory: EpisodicMemory, *args: Any, **kwargs: Any) -> int:
        decision_id = record(memory, *args, **kwargs)
        if not removed:
            removed.append(next(output.rglob("*.npz")))
            removed[0].unlink()
        return decision_id

    monkeypatch.setattr(EpisodicMemory, "record", record_then_lose_a_file)
    values = demo_values(output)
    config = write_config(tmp_path / "demo.toml", values)
    assert load_example("lift_demo").main(["--config", str(config)]) == 1

    # The attempts themselves all ran, so the exit code can only come from the check.
    run = only_run(output)
    for variant in ("base", "graph"):
        assert len(decisions(run, variant, "online")) == ONLINE
    assert sum(len(store_issues(run, variant, values)) for variant in ("base", "graph")) >= 1


def always(label: OutcomeLabel) -> Callable[[FakeLift], OutcomeLabel]:
    return lambda _: label


def reversed_after_calibration(fake: FakeLift) -> OutcomeLabel:
    """Calibration teaches the slow lift for glossy, then only the slow lift slips there."""
    if fake.count("label") < CALIBRATION or fake.regime.sliding_friction >= 0.5:
        return slippery(fake)
    slow = fake.params.lift_speed_m <= 0.01
    return OutcomeLabel.SLIP_DURING_LIFT if slow else OutcomeLabel.SUCCESS


@pytest.mark.parametrize(
    ("labeler", "memory_is_worse"),
    [
        (always(OutcomeLabel.SUCCESS), False),
        (always(OutcomeLabel.SLIP_DURING_LIFT), False),
        (reversed_after_calibration, True),
    ],
    ids=["all-succeed", "all-slip", "memory-worse"],
)
def test_an_unfavourable_result_is_not_an_error(
    labeler: Callable[[FakeLift], OutcomeLabel],
    memory_is_worse: bool,
    tmp_path: Path,
    output: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeLift(monkeypatch, labeler)
    config = write_config(tmp_path / "demo.toml", demo_values(output))
    assert load_example("lift_demo").main(["--config", str(config)]) == 0
    difference = successes(only_run(output), "graph") - successes(only_run(output), "base")
    assert difference < 0 if memory_is_worse else difference == 0


# --- 7. Custom proposer --------------------------------------------------------------------------


def test_the_custom_proposer_brings_its_own_families() -> None:
    candidates = load_example("custom_policy").propose()
    families = {c.action_family for c in candidates}
    assert families == {"fast_pinch", "slow_wrap"}
    assert families.isdisjoint(FAMILIES)
    best = {f: max(c.base_score for c in candidates if c.action_family == f) for f in families}
    assert best == {"fast_pinch": 1.00, "slow_wrap": 0.65}


def test_memory_overrides_the_custom_proposer_on_glossy_only(tmp_path: Path) -> None:
    policy = load_example("custom_policy")
    ranked = policy.run(tmp_path / "custom.sqlite")
    assert ranked.keys() == {"matte", "glossy"}

    glossy, matte = ranked["glossy"], ranked["matte"]
    assert glossy.override and glossy.fallback_reason is None
    assert glossy.selected.candidate.action_family == "slow_wrap"
    assert glossy.support >= 3 and glossy.margin >= 0.08
    assert not matte.override
    assert matte.selected_candidate_id == matte.base_candidate_id
    assert matte.selected.candidate.action_family == "fast_pinch"


def test_the_custom_policy_records_a_balanced_calibration(tmp_path: Path) -> None:
    policy = load_example("custom_policy")
    database = tmp_path / "custom.sqlite"
    policy.run(database)
    stored = rows(database, "SELECT finish, candidate_id, selector_source FROM decisions")
    assert {row["selector_source"] for row in stored} == {"calibration"}
    assert Counter((row["finish"], row["candidate_id"]) for row in stored) == {
        (finish, c.candidate_id): 4 for finish in ("matte", "glossy") for c in policy.propose()
    }
    (run,) = rows(database, "SELECT variant, config_json FROM runs")
    assert run["variant"] == "graph"
    assert json.loads(run["config_json"])["bandwidth"] == 0.5


def test_the_custom_policy_is_deterministic(tmp_path: Path) -> None:
    policy = load_example("custom_policy")
    assert policy.run(tmp_path / "a.sqlite") == policy.run(tmp_path / "b.sqlite")


def test_the_custom_policy_imports_only_the_public_api() -> None:
    assert CUSTOM_POLICY.is_file(), "examples/custom_policy.py does not exist"
    tree = ast.parse(CUSTOM_POLICY.read_text())
    public = set(episodic_memory.__all__)
    allowed = sys.stdlib_module_names | {"numpy"}
    library_names, refused = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "episodic_memory":
                    library_names.add(alias.asname or alias.name)
                elif alias.name.split(".")[0] not in allowed:
                    refused.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            if module == "episodic_memory":
                refused += [f"{module}.{a.name}" for a in node.names if a.name not in public]
            elif module.split(".")[0] not in allowed:
                refused.append(module)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in library_names and node.attr not in public:
                refused.append(f"episodic_memory.{node.attr}")
    assert refused == []


def test_the_custom_policy_leaves_no_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = load_example("custom_policy")
    working, temporary = tmp_path / "working", tmp_path / "temporary"
    working.mkdir()
    temporary.mkdir()
    monkeypatch.chdir(working)
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    assert policy.main() == 0
    assert list(working.iterdir()) == []
    assert list(temporary.iterdir()) == []


# --- 8. README -----------------------------------------------------------------------------------

SYNC = "uv sync --locked --all-extras"
FILE_SUFFIXES = {".csv", ".json", ".md", ".py", ".sh", ".sql", ".sqlite", ".toml"}
FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


def readme() -> str:
    path = ROOT / "README.md"
    assert path.is_file(), "README.md does not exist"
    return path.read_text()


def section(text: str, title: str) -> str:
    """The body below the first heading that matches `title`, up to one of the same level."""
    level = 0
    body: list[str] = []
    fenced = False
    for line in text.splitlines():
        fenced ^= line.startswith("```")
        heading = None if fenced else re.match(r"(#+)\s+(.*)", line)
        if level and heading and len(heading[1]) <= level:
            break
        if level:
            body.append(line)
        elif heading and re.search(title, heading[2], re.IGNORECASE):
            level = len(heading[1])
    assert level, f"no heading matches {title!r}"
    return "\n".join(body) + "\n"


def blocks(text: str, *languages: str) -> list[str]:
    return [content for language, content in FENCE.findall(text) if language in languages]


def commands(script: str) -> list[str]:
    """One normalized command per line, without prompts, comments and continuations."""
    lines = (line.strip() for line in script.replace("\\\n", " ").splitlines())
    split = (shlex.split(line.removeprefix("$ "), comments=True) for line in lines)
    return [shlex.join(words) for words in split if words]


def shell_commands(text: str) -> list[str]:
    return [line for block in blocks(text, "bash", "sh", "console") for line in commands(block)]


def gate_commands() -> list[str]:
    """What `gate_M7` runs, with its local variables filled in and without `env` prefixes."""
    gate = (ROOT / "scripts" / "gate.sh").read_text()
    body = re.search(r"^gate_M7\(\) \{\n(.*?)^\}", gate, re.MULTILINE | re.DOTALL)
    assert body, "gate_M7 is not implemented"
    script = body[1]
    for name, value in re.findall(r"^\s*local (\w+)=(\S+)$", script, re.MULTILINE):
        script = script.replace(f'"${name}"', value).replace(f"${name}", value)
    run = [line.removeprefix("run ") for line in commands(script) if line.startswith("run ")]
    return [line.removeprefix("env -u UV_LOCKED ") for line in run]


def test_the_quickstart_is_what_the_gate_runs() -> None:
    text = readme()
    quickstart = [line for line in shell_commands(section(text, r"quick ?start")) if line != SYNC]
    assert "uv run python examples/lift_demo.py --config configs/demo.toml" in quickstart
    assert "uv run python examples/custom_policy.py" in quickstart

    gate = gate_commands()
    assert [line for line in quickstart if line not in gate] == []
    assert quickstart == [line for line in gate if line in quickstart]  # the same order

    everything = shell_commands(text)
    assert SYNC in everything
    assert everything.index(SYNC) < everything.index(quickstart[0])


def test_every_link_and_path_in_the_readme_exists() -> None:
    text = readme()
    prose = FENCE.sub("", text)
    links = [target.split("#")[0] for target in re.findall(r"\]\(<?([^)\s>]+)", prose)]
    named = [target for target in links if target and not re.match(r"[a-z]+:", target)]
    words = re.findall(r"`([^`\n]+)`", prose)
    words += [word for line in shell_commands(text) for word in line.split()]
    # A path has a slash and is plain: no placeholder, pattern, option or URL. It also starts in
    # the repo or ends like a file, unlike a name such as `online/graph`.
    plain = (word for word in words if re.fullmatch(r"\.?\w[\w.-]*(/[\w.-]+)+/?", word))
    named += [
        word
        for word in plain
        if (ROOT / word.split("/")[0]).exists() or Path(word).suffix in FILE_SUFFIXES
    ]
    generated = ("dist/", "artifacts/demo")  # made by the build and the demo
    checked = {name for name in named if not name.startswith(generated)}
    assert "configs/demo.toml" in checked  # the quickstart names it, so the search works
    assert sorted(name for name in checked if not (ROOT / name).exists()) == []


def test_the_api_example_is_an_excerpt_of_the_custom_policy() -> None:
    examples = blocks(readme(), "python")
    assert examples, "the README has no python block"
    assert CUSTOM_POLICY.is_file(), "examples/custom_policy.py does not exist"
    source = "\n" + CUSTOM_POLICY.read_text()
    for example in examples:
        assert "\n" + example.strip("\n") + "\n" in source, example
    shown = "\n".join(examples)
    assert "EpisodicMemory.open(" in shown and ".rerank(" in shown and ".record(" in shown


def table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def test_the_result_rows_are_verbatim_from_the_report() -> None:
    report = (ROOT / "artifacts" / "m6" / "report.md").read_text()
    online = section(report, "online results").splitlines()
    results = section(readme(), r"^results\b")
    tables = re.findall(r"(?:^\|.*\n)+", results, re.MULTILINE)
    assert tables, "the results section has no table"

    conditions = ("base", "finish_rule", "vector", "flat", "graph")
    five_condition_tables = 0
    for table in tables:
        header, _, *table_rows = table.splitlines()
        assert table_rows, table
        assert [row for row in table_rows if row not in report.splitlines()] == []
        cells = [re.sub(r"[`*]|online/", "", cell) for cell in table_cells(header)]
        if len(cells) == 6 and tuple(cells[1:]) == conditions:  # the report's column order
            five_condition_tables += 1
            assert [row for row in table_rows if row not in online] == []
    assert five_condition_tables >= 1


def test_the_readme_has_a_limits_section() -> None:
    assert section(readme(), r"\blimit").strip()
