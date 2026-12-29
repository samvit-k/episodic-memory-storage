"""The finish-rule baseline: a fixed grasp per symbolic finish, without memory."""

from collections.abc import Sequence

from episodic_memory.core.errors import ValidationError
from episodic_memory.policies.calibration import FINISHES
from episodic_memory.policies.scripted_grasp import GraspCandidate


def choose_by_finish(finish: str, candidates: Sequence[GraspCandidate]) -> str:
    """ID of the best-ranked candidate on matte, or of the best-ranked cautious one on glossy.

    Raises:
        ValidationError: if the finish is unknown or no candidate fits it.
    """
    if finish not in FINISHES:
        raise ValidationError(f"finish must be one of {FINISHES}, got {finish!r}")
    eligible = [c for c in candidates if finish == "matte" or c.family == "cautious"]
    if not eligible:
        raise ValidationError(f"no candidate for a {finish} cube")
    return min(eligible, key=lambda candidate: candidate.base_rank).candidate_id
