"""Reads the frozen regimes file. Its physics is hidden: only `LiftSetup.grasp` is for policies."""

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from episodic_memory.adapters.lift.env import HiddenCube
from episodic_memory.adapters.lift.physics import (
    MATTE_SLIDING_FRICTION,
    PhysicsRegime,
    matte_regime,
)
from episodic_memory.core.errors import ValidationError
from episodic_memory.core.types import checked_int, checked_text, finite_number
from episodic_memory.policies.calibration import FINISHES, Finish
from episodic_memory.policies.scripted_grasp import GraspSetting

_SCHEMA_VERSION: Final = 1
_MATTE: Final = {"mass": "compiled_default", "sliding_friction": MATTE_SLIDING_FRICTION}


@dataclass(frozen=True, slots=True)
class LiftSetup:
    """The frozen regimes and grasp setting."""

    glossy: PhysicsRegime
    grasp: GraspSetting
    sha256: str  # of the file's bytes

    def regime(self, finish: Finish, cube: HiddenCube) -> PhysicsRegime:
        """The hidden physics behind a finish."""
        if finish not in FINISHES:
            raise ValidationError(f"finish must be one of {FINISHES}, got {finish!r}")
        return matte_regime(cube) if finish == "matte" else self.glossy


def read_toml(path: Path) -> tuple[dict[str, Any], str]:
    """The content of a TOML file and the SHA-256 of its bytes.

    Raises:
        OSError: if the file cannot be read.
        ValidationError: if it is not TOML.
    """
    content = path.read_bytes()
    try:
        return tomllib.loads(content.decode()), hashlib.sha256(content).hexdigest()
    except ValueError as error:
        raise ValidationError(f"{path} is not valid TOML: {error}") from error


def load_lift_setup(path: Path) -> LiftSetup:
    """Read and check `configs/regimes.toml`.

    Raises:
        OSError: if the file cannot be read.
        ValidationError: if it is not TOML, has another schema version, lacks a key, holds an
            invalid value, or describes a matte regime other than the one the code applies.
    """
    declared, sha256 = read_toml(path)
    try:
        version, matte = declared["schema_version"], declared["matte"]
        glossy, grasp = _table(declared, "glossy"), _table(declared, "grasp")
        if type(version) is not int or version != _SCHEMA_VERSION:
            raise ValidationError(f"schema_version must be {_SCHEMA_VERSION}, got {version!r}")
        if matte != _MATTE:
            raise ValidationError(f"matte must be {_MATTE}, got {matte}")
        return LiftSetup(
            glossy=PhysicsRegime(
                mass_kg=_number(glossy, "mass_kg"),
                sliding_friction=_number(glossy, "sliding_friction"),
            ),
            grasp=GraspSetting(
                name=checked_text("name", grasp["name"]),
                standard_lift_speed_m=_number(grasp, "standard_lift_speed_m"),
                standard_dwell_steps=_steps(grasp, "standard_dwell_steps"),
                cautious_lift_speed_m=_number(grasp, "cautious_lift_speed_m"),
                cautious_dwell_steps=_steps(grasp, "cautious_dwell_steps"),
            ),
            sha256=sha256,
        )
    except KeyError as error:
        raise ValidationError(f"{path} lacks {error}") from error
    except ValueError as error:
        raise ValidationError(f"{path}: {error}") from error


def _table(declared: dict[str, Any], name: str) -> dict[str, Any]:
    table = declared[name]
    if not isinstance(table, dict):
        raise ValidationError(f"{name} must be a table, got {table!r}")
    return table


def _number(table: dict[str, Any], name: str) -> float:
    return finite_number(name, table[name])


def _steps(table: dict[str, Any], name: str) -> int:
    return checked_int(name, table[name], least=1)
