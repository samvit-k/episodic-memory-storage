"""Checklist 4.1: the core library never loads or imports simulator code."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

import episodic_memory

PACKAGE = Path(episodic_memory.__file__).parent
FORBIDDEN = ("robosuite", "mujoco", "episodic_memory.adapters", "episodic_memory.policies")


def loaded_modules(statement: str) -> set[str]:
    code = f"import json, sys\n{statement}\nprint(json.dumps(sorted(sys.modules)))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return set(json.loads(result.stdout))


def is_under(module: str, parents: tuple[str, ...]) -> bool:
    return any(module == parent or module.startswith(f"{parent}.") for parent in parents)


def test_importing_the_library_loads_no_simulator_code() -> None:
    loaded = loaded_modules("from episodic_memory import EpisodicMemory")
    assert "episodic_memory.core.memory" in loaded
    assert not [module for module in loaded if is_under(module, FORBIDDEN)]


def test_importing_the_lift_schema_loads_no_simulator() -> None:
    loaded = loaded_modules("import episodic_memory.adapters.lift.memory_schema")
    assert not [module for module in loaded if is_under(module, ("robosuite", "mujoco"))]
    lift = "episodic_memory.adapters.lift"
    assert not loaded & {f"{lift}.{name}" for name in ("env", "executor", "outcome", "physics")}


def imported_modules(path: Path) -> set[str]:
    """Absolute dotted names of everything a source file imports, at any nesting level."""
    package = ("episodic_memory", *path.relative_to(PACKAGE).parent.parts)
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else ()
            module = ".".join((*base, *([node.module] if node.module else [])))
            if module == "episodic_memory":  # the interesting part is what is taken from it
                names |= {f"{module}.{alias.name}" for alias in node.names}
            else:
                names.add(module)
    return names


@pytest.mark.parametrize("directory", ["core", "storage"])
def test_core_and_storage_import_only_the_stdlib_numpy_and_each_other(directory: str) -> None:
    files = sorted((PACKAGE / directory).rglob("*.py"))
    assert len(files) > 1
    allowed = ("episodic_memory.core", "episodic_memory.storage", "episodic_memory.__version__")
    for path in files:
        for module in imported_modules(path):
            top = module.split(".")[0]
            assert top in sys.stdlib_module_names or top == "numpy" or is_under(module, allowed), (
                f"{path.name} imports {module}"
            )


def test_lift_schema_imports_only_core_and_the_proposer() -> None:
    imported = imported_modules(PACKAGE / "adapters" / "lift" / "memory_schema.py")
    allowed = ("episodic_memory.core", "episodic_memory.policies.scripted_grasp")
    ours = {module for module in imported if is_under(module, ("episodic_memory",))}
    assert ours and all(is_under(module, allowed) for module in ours), ours
    assert not {m for m in imported if is_under(m, ("robosuite", "mujoco"))}
