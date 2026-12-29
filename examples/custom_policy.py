"""Use episodic memory with your own proposer. Needs only numpy and `episodic_memory`.

`execute` is a toy stand-in for a robot. It is not physics, and its outcomes are not a result.
"""

import tempfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from episodic_memory import (
    Candidate,
    Context,
    EpisodicMemory,
    FeatureGroup,
    FeatureKind,
    FeatureSchema,
    MemoryConfig,
    NumericFeature,
    Outcome,
    RankedCandidates,
)

FINISHES = ("matte", "glossy")
ATTEMPTS_PER_CANDIDATE = 4  # per finish; the critic needs a support of at least 3

# Every context and candidate must have exactly the fields that the schema declares.
SCHEMA = FeatureSchema(
    version="custom-features-1",
    history_length=0,
    groups=(
        FeatureGroup("finish", FeatureKind.CATEGORICAL, 2.0, field="finish", values=FINISHES),
        FeatureGroup("family", FeatureKind.FAMILY, 2.0, values=("fast_pinch", "slow_wrap")),
        FeatureGroup(
            "motion",
            FeatureKind.PARAMETER,
            1.0,
            features=(NumericFeature("close_speed_m_per_s", 0.0, 0.2),),
        ),
    ),
)

CONFIG = MemoryConfig(
    experiment_id="custom-policy",
    run_id="custom-policy/graph",
    variant="graph",
    seed=0,
    pose_sequence_id="none",
    regime_schedule_id="none",
    candidate_set_version="custom-candidates-1",
    feature_schema=SCHEMA,
    bandwidth=0.5,
    software_versions={"numpy": np.__version__},
)


def propose() -> tuple[Candidate, ...]:
    """The proposer: it always prefers the fast pinch and knows nothing of past outcomes."""
    return (
        Candidate("fast_pinch_0", "fast_pinch", {"close_speed_m_per_s": 0.2}, 1.00, base_rank=1),
        Candidate("slow_wrap_0", "slow_wrap", {"close_speed_m_per_s": 0.05}, 0.65, base_rank=2),
    )


def execute(finish: str, candidate: Candidate) -> tuple[Outcome, dict[str, NDArray[np.float64]]]:
    """A toy stand-in: a fast pinch drops glossy objects, and everything else works."""
    slips = finish == "glossy" and candidate.action_family == "fast_pinch"
    peak_m = 0.01 if slips else 0.06
    outcome = Outcome(
        label="slip_during_lift" if slips else "success",
        failure_type="slip_during_lift" if slips else None,
        return_value=0.0 if slips else 1.0,
        measurements={
            "max_cube_height_m": peak_m,
            "grasp_established": True,
            "hold_steps": 0 if slips else 20,
        },
    )
    return outcome, {"height_m": np.linspace(0.0, peak_m, 5)}


def run(database: Path) -> dict[str, RankedCandidates]:
    """Record a balanced calibration, then rank the candidates once per finish."""
    memory = EpisodicMemory.open(database, CONFIG)
    contexts = {finish: Context({}, {"finish": finish}, ()) for finish in FINISHES}
    for _ in range(ATTEMPTS_PER_CANDIDATE):
        for finish, context in contexts.items():
            for candidate in propose():
                ranked = memory.rerank(context, propose())
                outcome, trajectory = execute(finish, candidate)
                memory.record(
                    ranked,
                    outcome,
                    trajectory,
                    executed_candidate_id=candidate.candidate_id,
                    selector_source="calibration",
                )
    return {finish: memory.rerank(context, propose()) for finish, context in contexts.items()}


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        rankings = run(Path(directory) / "custom.sqlite")
    print("Toy outcomes, not physics and not a result.")
    for finish, ranked in rankings.items():
        reason = "memory override" if ranked.override else "base choice kept"
        print(
            f"{finish}: {ranked.selected_candidate_id} ({reason}), "
            f"support {ranked.support:.2f}, margin {ranked.margin:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
