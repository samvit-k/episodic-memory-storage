"""Shared fixtures for the M4 tests.

The memory library is imported inside the fixtures, so collecting the physics and executor tests
does not depend on it. No fixture here is autouse.
"""

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from episodic_memory import Candidate, Context, MemoryConfig


@pytest.fixture
def matte() -> "Context":
    from memory_helpers import lift_context

    return lift_context("matte")


@pytest.fixture
def glossy() -> "Context":
    from memory_helpers import lift_context

    return lift_context("glossy")


@pytest.fixture
def candidates() -> "tuple[Candidate, ...]":
    """The 12 core candidates of grasp setting B, in rank order."""
    from memory_helpers import lift_candidates

    return lift_candidates()


@pytest.fixture(scope="session")
def _calibrated_templates(
    tmp_path_factory: pytest.TempPathFactory,
) -> "Callable[[str], tuple[Path, MemoryConfig]]":
    from memory_helpers import calibration_attempts, fill, lift_candidates, make_config

    from episodic_memory import EpisodicMemory

    built: dict[str, tuple[Path, MemoryConfig]] = {}

    def build(variant: str) -> "tuple[Path, MemoryConfig]":
        if variant not in built:
            directory = tmp_path_factory.mktemp(f"calibrated-{variant}")
            config = make_config(variant)
            memory = EpisodicMemory.open(directory / "memory.db", config)
            fill(memory, calibration_attempts(), candidates=lift_candidates())
            built[variant] = (directory, config)
        return built[variant]

    return build


@pytest.fixture
def calibrated(
    _calibrated_templates: "Callable[[str], tuple[Path, MemoryConfig]]", tmp_path: Path
) -> "Callable[[str], tuple[Path, MemoryConfig]]":
    """Copy a store holding `calibration_attempts()` for a variant: (database path, config)."""

    def copy(variant: str) -> "tuple[Path, MemoryConfig]":
        source, config = _calibrated_templates(variant)
        target = tmp_path / f"calibrated-{variant}"
        shutil.copytree(source, target)
        return target / "memory.db", config

    return copy
