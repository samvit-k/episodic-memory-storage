"""Seeded cube poses and finish blocks. Every variant of a seed gets the same schedule."""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

from episodic_memory.core.types import checked_int
from episodic_memory.policies.calibration import Finish, plan_calibration
from episodic_memory.policies.scripted_grasp import GraspCandidate

POSE_SEQUENCE_VERSION: Final = "lift-poses-1"
REGIME_SCHEDULE_VERSION: Final = "lift-mgmg-1"
ONLINE_BLOCKS: Final[tuple[Finish, ...]] = ("matte", "glossy", "matte", "glossy")
ATTEMPTS_PER_BLOCK: Final = 20

# Separate streams, so that online poses do not depend on whether calibration ran.
_CALIBRATION_POSE_STREAM: Final = 10
_ONLINE_POSE_STREAM: Final = 12
_MAX_OFFSET_M: Final = 0.03
_MAX_YAW_RAD: Final = math.pi / 4
_CALIBRATION_ATTEMPTS: Final = 64  # 4 families, 2 finishes, 8 attempts each


@dataclass(frozen=True, slots=True)
class Pose:
    """Scheduled cube placement in the world frame."""

    x_m: float
    y_m: float
    yaw_rad: float


@dataclass(frozen=True, slots=True)
class ScheduledAttempt:
    """One attempt, fixed before the run starts."""

    seed: int
    phase: Literal["calibration", "online"]
    index: int  # 0-based within the phase
    block_index: int  # 0 for calibration, 1 to 4 online
    finish: Finish
    pose: Pose
    candidate_id: str | None  # None online, where the policy chooses


def calibration_schedule(
    seed: int, candidates: Sequence[GraspCandidate]
) -> tuple[ScheduledAttempt, ...]:
    """The balanced calibration attempts of a seed.

    Raises:
        ValidationError: if the seed is not a non-negative int, or there are no candidates.
    """
    plan = plan_calibration(seed, candidates)
    poses = _poses(seed, _CALIBRATION_POSE_STREAM)
    return tuple(
        ScheduledAttempt(
            seed=seed,
            phase="calibration",
            index=index,
            block_index=0,
            finish=choice.finish,
            pose=next(poses),
            candidate_id=choice.candidate_id,
        )
        for index, choice in enumerate(plan)
    )


def online_schedule(
    seed: int, attempts_per_block: int = ATTEMPTS_PER_BLOCK
) -> tuple[ScheduledAttempt, ...]:
    """The online attempts of a seed, block after block.

    Raises:
        ValidationError: if the seed is not a non-negative int, or a block has no attempts.
    """
    checked_int("seed", seed, least=0)
    checked_int("attempts_per_block", attempts_per_block, least=1)
    poses = _poses(seed, _ONLINE_POSE_STREAM)
    return tuple(
        ScheduledAttempt(
            seed=seed,
            phase="online",
            index=block * attempts_per_block + position,
            block_index=block + 1,
            finish=finish,
            pose=next(poses),
            candidate_id=None,
        )
        for block, finish in enumerate(ONLINE_BLOCKS)
        for position in range(attempts_per_block)
    )


def pose_sequence_id(seed: int) -> str:
    """Names the pose streams of a seed."""
    checked_int("seed", seed, least=0)
    return f"{POSE_SEQUENCE_VERSION}/seed-{seed}"


def regime_schedule_id(*, calibrated: bool, attempts_per_block: int, regimes_sha256: str) -> str:
    """Names the block structure and the regimes file behind it."""
    checked_int("attempts_per_block", attempts_per_block, least=1)
    calibration = _CALIBRATION_ATTEMPTS if calibrated else 0
    return (
        f"{REGIME_SCHEDULE_VERSION}/calibration-{calibration}"
        f"/block-{attempts_per_block}/regimes-{regimes_sha256[:8]}"
    )


def _poses(seed: int, stream: int) -> Iterator[Pose]:
    rng = np.random.default_rng([seed, stream])
    while True:
        x, y, yaw = (
            float(rng.uniform(-limit, limit))
            for limit in (_MAX_OFFSET_M, _MAX_OFFSET_M, _MAX_YAW_RAD)
        )
        yield Pose(x, y, yaw)
