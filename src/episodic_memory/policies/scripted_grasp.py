"""Scripted grasp proposer and base ranker for the Lift cube.

Neither the candidates nor their base scores depend on the cube's finish or on past outcomes.
"""

import math
from dataclasses import dataclass, fields
from typing import Final, Literal

CANDIDATE_SET_VERSION: Final = "lift-grasp-1"

Family = Literal["standard", "offset", "yaw", "cautious"]

_MAX_OFFSET_M: Final = 0.015
_MAX_YAW_RAD: Final = math.pi / 4
_APPROACH_RANGE_M: Final = (0.05, 0.15)
_MAX_SPEED_M: Final = 0.05
_MAX_DWELL_STEPS: Final = 30
_MAX_HOLD_STEPS: Final = 20
_LIFT_HEIGHT_RANGE_M: Final = (0.03, 0.15)

_DESCEND_SPEED_M: Final = 0.04
_LIFT_HEIGHT_M: Final = 0.06
_HOLD_STEPS: Final = 20

# In rank order: family, variant, offset x, offset y, yaw, approach height, base score.
_TABLE: Final[tuple[tuple[Family, int, float, float, float, float, float], ...]] = (
    ("standard", 0, 0.0, 0.0, 0.0, 0.10, 1.00),
    ("standard", 1, 0.0, 0.0, 0.0, 0.08, 0.99),
    ("standard", 2, 0.0, 0.0, 0.0, 0.12, 0.98),
    ("offset", 0, 0.008, 0.0, 0.0, 0.10, 0.75),
    ("offset", 1, -0.008, 0.0, 0.0, 0.10, 0.74),
    ("offset", 2, 0.0, 0.008, 0.0, 0.10, 0.73),
    ("yaw", 0, 0.0, 0.0, 0.15, 0.10, 0.70),
    ("yaw", 1, 0.0, 0.0, -0.15, 0.10, 0.69),
    ("yaw", 2, 0.0, 0.0, 0.30, 0.10, 0.68),
    ("cautious", 0, 0.0, 0.0, 0.0, 0.10, 0.65),
    ("cautious", 1, 0.0, 0.0, 0.0, 0.08, 0.64),
    ("cautious", 2, 0.0, 0.0, 0.0, 0.12, 0.63),
)


@dataclass(frozen=True, slots=True)
class GraspParams:
    """Parameters of one scripted grasp.

    Speeds are commanded position deltas per control step, not achieved travel.

    Raises:
        ValueError: if a value is not finite, has the wrong type or is out of range.
    """

    offset_x_m: float  # grasp frame, along the pad width (perpendicular to the closing axis)
    offset_y_m: float  # grasp frame, along the closing axis
    yaw_rad: float  # added to the cube yaw
    approach_height_m: float  # above the cube centre
    descend_speed_m: float
    close_dwell_steps: int  # control steps after both fingers touch the cube
    lift_speed_m: float
    lift_height_m: float  # gripper rise
    hold_steps: int

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not math.isfinite(value):
                raise ValueError(f"{field.name} must be finite, got {value}")
        for name in ("offset_x_m", "offset_y_m"):
            _check_range(name, getattr(self, name), -_MAX_OFFSET_M, _MAX_OFFSET_M)
        _check_range("yaw_rad", self.yaw_rad, -_MAX_YAW_RAD, _MAX_YAW_RAD)
        _check_range("approach_height_m", self.approach_height_m, *_APPROACH_RANGE_M)
        _check_range("lift_height_m", self.lift_height_m, *_LIFT_HEIGHT_RANGE_M)
        for name in ("descend_speed_m", "lift_speed_m"):
            speed = getattr(self, name)
            if not 0 < speed <= _MAX_SPEED_M:
                raise ValueError(f"{name} must be in (0, {_MAX_SPEED_M}], got {speed}")
        for name, most in (
            ("close_dwell_steps", _MAX_DWELL_STEPS),
            ("hold_steps", _MAX_HOLD_STEPS),
        ):
            steps = getattr(self, name)
            if type(steps) is not int:
                raise ValueError(f"{name} must be an int, got {steps!r}")
            _check_range(name, steps, 1, most)


@dataclass(frozen=True, slots=True)
class GraspSetting:
    """Lift speed and dwell of the standard and cautious grasps."""

    name: str
    standard_lift_speed_m: float
    standard_dwell_steps: int
    cautious_lift_speed_m: float
    cautious_dwell_steps: int


@dataclass(frozen=True, slots=True)
class GraspCandidate:
    """One proposed grasp with its base score and rank."""

    candidate_id: str
    family: Family
    variant: int
    params: GraspParams
    base_score: float
    base_rank: int  # 1 is best


def propose(setting: GraspSetting) -> tuple[GraspCandidate, ...]:
    """The 12 candidates in base-rank order.

    Raises:
        ValueError: if the setting's speeds or dwells are out of range.
    """
    candidates = []
    for rank, row in enumerate(_TABLE, start=1):
        family, variant, offset_x, offset_y, yaw, approach, score = row
        if family == "cautious":
            speed, dwell = setting.cautious_lift_speed_m, setting.cautious_dwell_steps
        else:
            speed, dwell = setting.standard_lift_speed_m, setting.standard_dwell_steps
        params = GraspParams(
            offset_x_m=offset_x,
            offset_y_m=offset_y,
            yaw_rad=yaw,
            approach_height_m=approach,
            descend_speed_m=_DESCEND_SPEED_M,
            close_dwell_steps=dwell,
            lift_speed_m=speed,
            lift_height_m=_LIFT_HEIGHT_M,
            hold_steps=_HOLD_STEPS,
        )
        candidates.append(
            GraspCandidate(f"{family}_{variant}", family, variant, params, score, rank)
        )
    return tuple(candidates)


def _check_range(name: str, value: float, low: float, high: float) -> None:
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {value}")
