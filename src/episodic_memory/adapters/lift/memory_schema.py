"""The Lift feature schema, and scripted grasps as memory candidates."""

import math
from collections.abc import Sequence
from dataclasses import asdict
from typing import Final

from episodic_memory.core.config import FeatureGroup, FeatureKind, FeatureSchema, NumericFeature
from episodic_memory.core.types import Candidate
from episodic_memory.policies.scripted_grasp import GraspCandidate

# Weights are frozen in docs/plans/v1-plan.md. Cube z is absent because it reveals the hidden size.
LIFT_FEATURE_SCHEMA: Final = FeatureSchema(
    version="lift-features-1",
    history_length=5,
    groups=(
        FeatureGroup(
            "finish", FeatureKind.CATEGORICAL, 2.0, field="finish", values=("matte", "glossy")
        ),
        FeatureGroup(
            "relative_pose",  # cube minus gripper
            FeatureKind.NUMERIC,
            1.0,
            features=(
                NumericFeature("rel_x_m", -0.20, 0.20),
                NumericFeature("rel_y_m", -0.20, 0.20),
            ),
        ),
        FeatureGroup(
            "cube_yaw",
            FeatureKind.UNIT_VECTOR,
            0.5,
            features=(
                NumericFeature("cube_yaw_sin", -1.0, 1.0),
                NumericFeature("cube_yaw_cos", -1.0, 1.0),
            ),
        ),
        FeatureGroup(
            "gripper_width",
            FeatureKind.NUMERIC,
            0.25,
            features=(NumericFeature("gripper_width_m", 0.0, 0.08),),
        ),
        FeatureGroup(
            "recent_history", FeatureKind.HISTORY, 0.25, values=("success", "slip_during_lift")
        ),
        FeatureGroup(
            "family", FeatureKind.FAMILY, 2.0, values=("standard", "offset", "yaw", "cautious")
        ),
        FeatureGroup(
            "grasp_parameters",
            FeatureKind.PARAMETER,
            1.0,
            features=(
                NumericFeature("offset_x_m", -0.015, 0.015),
                NumericFeature("offset_y_m", -0.015, 0.015),
                NumericFeature("yaw_rad", -math.pi / 4, math.pi / 4),
                NumericFeature("approach_height_m", 0.05, 0.15),
                NumericFeature("descend_speed_m", 0.0, 0.05),
                NumericFeature("close_dwell_steps", 1, 30),
                NumericFeature("lift_speed_m", 0.0, 0.05),
                NumericFeature("lift_height_m", 0.03, 0.15),
                NumericFeature("hold_steps", 1, 20),
            ),
        ),
    ),
    context_only=("cube_x_m", "cube_y_m", "gripper_x_m", "gripper_y_m", "gripper_z_m"),
)


def to_core_candidates(candidates: Sequence[GraspCandidate]) -> tuple[Candidate, ...]:
    """The same grasps as memory candidates, with their IDs, order, scores and ranks."""
    return tuple(
        Candidate(
            candidate_id=grasp.candidate_id,
            action_family=grasp.family,
            params=asdict(grasp.params),
            base_score=grasp.base_score,
            base_rank=grasp.base_rank,
        )
        for grasp in candidates
    )
