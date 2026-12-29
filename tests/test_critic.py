"""Checklist 4.6: critic scores and the override decision.

final = base + 0.7 * remembered_return - 0.9 * failure_risk, from docs/plans/v1-plan.md. The
decision steps are the `decide` table in the unpublished M4 specification.
"""

import dataclasses
import itertools
import math
from collections.abc import Sequence

import pytest
from memory_helpers import make_config

from episodic_memory import Candidate, FallbackReason, ScoredCandidate
from episodic_memory.core.critic import CriticDecision, decide, score_candidate
from episodic_memory.core.types import Evidence, EvidenceRecord

CONFIG = make_config("graph")


def candidate(rank: int, base: float) -> Candidate:
    return Candidate(f"c{rank}", "family", {"speed_m": 0.1}, base, rank)


def evidence(records: Sequence[tuple[float, bool, float]]) -> Evidence:
    """(weight, succeeded, raw return) per record."""
    return Evidence(
        tuple(
            EvidenceRecord(
                decision_id=i,
                distance=0.1,
                hops=0,
                weight=w,
                succeeded=ok,
                return_value=r,
                paths=(),
            )
            for i, (w, ok, r) in enumerate(records, start=1)
        )
    )


def tries(successes: int, success_return: float, *, of: int = 10, weight: float = 0.8) -> Evidence:
    """Equal-weight records. Ten of 0.8 give support 8, the cap."""
    failures = of - successes
    return evidence(
        [(weight, True, success_return)] * successes + [(weight, False, -0.12)] * failures
    )


# --- score_candidate -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "final"),
    [
        ("combined", 0.936),  # 0.65 + 0.7 * 0.73 - 0.9 * 0.25
        ("return_only", 1.161),  # 0.65 + 0.511
        ("risk_only", 0.425),  # 0.65 - 0.225
    ],
)
def test_formula_by_hand(mode: str, final: float) -> None:
    """Weights 1, 0.5, 0.5 with returns 0.96, -0.15 and 1.2, the last two clipped to 0 and 1.

    return = (0.96 + 0 + 0.5) / 2 = 0.73, risk = 0.5 / 2 = 0.25,
    uncertainty = sqrt(0.25 * 0.75 / 2) = 0.3061862. Without clipping the return is 0.7425.
    """
    records = evidence([(1.0, True, 0.96), (0.5, False, -0.15), (0.5, True, 1.2)])
    source = candidate(3, 0.65)
    scored = score_candidate(source, records, make_config("graph", critic_mode=mode))
    assert scored.candidate == source and scored.evidence == records
    assert scored.support == pytest.approx(2.0)
    assert scored.remembered_return == pytest.approx(0.73)
    assert scored.failure_risk == pytest.approx(0.25)
    assert scored.uncertainty == pytest.approx(0.3061862, abs=1e-7)
    assert scored.final_score == pytest.approx(final)


def test_every_failure_counts_as_zero_return() -> None:
    scored = score_candidate(candidate(1, 1.0), tries(0, 1.0), CONFIG)
    assert scored.remembered_return == 0.0
    assert scored.failure_risk == pytest.approx(1.0)
    assert scored.uncertainty == pytest.approx(0.0, abs=1e-7)
    assert scored.final_score == pytest.approx(0.1)


def test_no_evidence_leaves_the_base_score() -> None:
    scored = score_candidate(candidate(1, 0.65), evidence([]), CONFIG)
    assert (scored.support, scored.remembered_return, scored.failure_risk) == (0.0, 0.0, 0.0)
    assert scored.uncertainty is None
    assert scored.final_score == 0.65


def test_weights_come_from_the_config() -> None:
    config = make_config("graph", return_weight=0.5, risk_weight=0.2)
    scored = score_candidate(candidate(1, 0.5), tries(5, 1.0), config)
    assert scored.final_score == pytest.approx(0.5 + 0.5 * 0.5 - 0.2 * 0.5)


# --- The plan's checked arithmetic ---------------------------------------------------------------


def contest(
    base: Evidence, other_base: float, other: Evidence, mode: str = "combined"
) -> CriticDecision:
    config = make_config("graph", critic_mode=mode)
    return decide(
        [
            score_candidate(candidate(1, 1.0), base, config),
            score_candidate(candidate(2, other_base), other, config),
        ],
        config,
    )


def test_glossy_override_is_reachable_at_the_m3_minimums() -> None:
    """Standard 1 + 0.7*0.40 - 0.9*0.6 = 0.74. Cautious 0.65 + 0.7*0.7*0.95 - 0.9*0.3 = 0.8455."""
    decision = contest(tries(4, 1.00), 0.65, tries(7, 0.95))
    assert decision.override and decision.selected_candidate_id == "c2"
    assert decision.margin == pytest.approx(0.1055)
    assert decision.support == pytest.approx(8.0)
    assert decision.uncertainty == pytest.approx(math.sqrt(0.21 / 8))
    assert decision.fallback_reason is None


@pytest.mark.parametrize("standard_return", [0.95, 1.00])
def test_no_matte_overcorrection_towards_cautious(standard_return: float) -> None:
    """Standard 1 + 0.7*0.8*0.95 - 0.18 = 1.352, or 1.38 at return 1. Cautious 0.65 + 0.7 = 1.35."""
    decision = contest(tries(8, standard_return), 0.65, tries(10, 1.00))
    assert decision.selected_candidate_id == decision.winner_candidate_id == "c1"
    assert not decision.override and decision.fallback_reason is None
    assert decision.margin == 0.0


def test_no_matte_overcorrection_towards_offset() -> None:
    """Offset 0.75 + 0.7 = 1.45 against 1.38: the winner, but only by 0.07."""
    decision = contest(tries(8, 1.0), 0.75, tries(10, 1.0))
    assert decision.winner_candidate_id == "c2" and decision.selected_candidate_id == "c1"
    assert not decision.override
    assert decision.fallback_reason is FallbackReason.LOW_MARGIN
    assert decision.margin == pytest.approx(0.07)


def test_modes_can_disagree_on_the_same_evidence() -> None:
    """Glossy minimums: return only 1.28 against 1.1155, risk only 0.46 against 0.38."""
    base, other = tries(4, 1.00), tries(7, 0.95)
    assert contest(base, 0.65, other, "return_only").selected_candidate_id == "c1"
    risk_only = contest(base, 0.65, other, "risk_only")
    assert risk_only.selected_candidate_id == "c1"
    # With cautious at 90% the risk-only margin is 0.56 - 0.46 = 0.10.
    assert contest(base, 0.65, tries(9, 0.95), "risk_only").override


# --- decide --------------------------------------------------------------------------------------


def scored(
    rank: int, final: float, support: float = 6.0, uncertainty: float | None = 0.1
) -> ScoredCandidate:
    """A candidate with a chosen final score, support and uncertainty."""
    records = evidence([(support / 8, True, 1.0)] * 8) if support else evidence([])
    return ScoredCandidate(
        candidate=candidate(rank, 1.0 - rank / 100),
        evidence=records,
        remembered_return=1.0 if support else 0.0,
        failure_risk=0.0,
        support=support,
        uncertainty=uncertainty if support else None,
        final_score=final,
    )


def test_clear_winner_overrides() -> None:
    assert decide([scored(1, 1.0), scored(2, 1.3, 5.0, 0.2)], CONFIG) == CriticDecision(
        base_candidate_id="c1",
        selected_candidate_id="c2",
        winner_candidate_id="c2",
        override=True,
        fallback_reason=None,
        support=5.0,
        margin=pytest.approx(0.3),
        uncertainty=0.2,
    )


@pytest.mark.parametrize("variant", ["base", "finish_rule"])
def test_step_1_variants_without_memory_keep_the_base(variant: str) -> None:
    decision = decide([scored(1, 1.0), scored(2, 1.5)], make_config(variant))
    assert decision.selected_candidate_id == "c1" and not decision.override
    assert decision.fallback_reason is FallbackReason.MEMORY_DISABLED
    assert decision.margin == 0.0


def test_step_2_low_support_reports_the_base_choice() -> None:
    decision = decide([scored(1, 1.0, 1.5, 0.3), scored(2, 1.5, 2.9, 0.2)], CONFIG)
    assert decision.selected_candidate_id == "c1" and not decision.override
    assert decision.winner_candidate_id is None
    assert decision.fallback_reason is FallbackReason.LOW_SUPPORT
    assert (decision.support, decision.margin, decision.uncertainty) == (1.5, 0.0, 0.3)


def test_step_2_with_an_empty_memory() -> None:
    decision = decide([scored(1, 1.0, 0.0), scored(2, 0.9, 0.0)], CONFIG)
    assert decision.fallback_reason is FallbackReason.LOW_SUPPORT
    assert decision.support == 0.0 and decision.uncertainty is None


def test_step_3_winner_is_the_base_choice() -> None:
    """Its high uncertainty is no conflict: nothing is overridden."""
    decision = decide([scored(1, 1.2, 4.0, 0.4), scored(2, 1.1)], CONFIG)
    assert decision.winner_candidate_id == decision.selected_candidate_id == "c1"
    assert not decision.override and decision.fallback_reason is None
    assert (decision.support, decision.margin, decision.uncertainty) == (4.0, 0.0, 0.4)


def test_step_4_base_choice_needs_its_own_support() -> None:
    """Also low margin and conflicting, so this checks that step 4 comes first."""
    decision = decide([scored(1, 1.0, 2.0), scored(2, 1.05, 5.0, 0.4)], CONFIG)
    assert decision.selected_candidate_id == "c1" and decision.winner_candidate_id == "c2"
    assert decision.fallback_reason is FallbackReason.BASE_LOW_SUPPORT
    assert decision.support == 5.0 and decision.margin == pytest.approx(0.05)


def test_step_4_margin_can_be_negative() -> None:
    decision = decide([scored(1, 1.4, 2.0), scored(2, 1.0)], CONFIG)
    assert decision.fallback_reason is FallbackReason.BASE_LOW_SUPPORT
    assert decision.margin == pytest.approx(-0.4)


def test_step_5_comes_before_step_6() -> None:
    decision = decide([scored(1, 1.0), scored(2, 1.05, 5.0, 0.4)], CONFIG)
    assert decision.fallback_reason is FallbackReason.LOW_MARGIN
    assert decision.selected_candidate_id == "c1" and not decision.override


def test_step_6_conflicting_evidence_falls_back() -> None:
    decision = decide([scored(1, 1.0), scored(2, 1.5, 3.5, 0.26)], CONFIG)
    assert decision.fallback_reason is FallbackReason.CONFLICT
    assert decision.selected_candidate_id == "c1" and not decision.override
    assert decision.winner_candidate_id == "c2"
    assert (decision.support, decision.uncertainty) == (3.5, 0.26)
    assert decision.margin == pytest.approx(0.5)


# On the threshold and within rounding (5e-10) memory may override; 1e-6 below it may not.
@pytest.mark.parametrize(
    ("shift", "override"), [(0.0, True), (1e-6, True), (-5e-10, True), (-1e-6, False)]
)
def test_threshold_boundaries(shift: float, override: bool) -> None:
    winner = decide([scored(1, 1.0), scored(2, 1.3, 3.0 + shift)], CONFIG)
    assert winner.override is override
    if not override:  # the base choice is then the only supported candidate
        assert winner.winner_candidate_id == "c1" and winner.fallback_reason is None

    base = decide([scored(1, 1.0, 3.0 + shift), scored(2, 1.3)], CONFIG)
    assert base.override is override
    assert base.fallback_reason is (None if override else FallbackReason.BASE_LOW_SUPPORT)

    margin = decide([scored(1, 0.0), scored(2, 0.08 + shift)], CONFIG)
    assert margin.override is override
    assert margin.fallback_reason is (None if override else FallbackReason.LOW_MARGIN)

    conflict = decide([scored(1, 1.0), scored(2, 1.3, 6.0, 0.25 - shift)], CONFIG)
    assert conflict.override is override
    assert conflict.fallback_reason is (None if override else FallbackReason.CONFLICT)


def test_margin_boundary_survives_float_rounding() -> None:
    """0.98 - 0.90 is 0.07999999999999996 in binary, and still counts as 0.08."""
    assert 0.98 - 0.90 < 0.08
    assert decide([scored(1, 0.90), scored(2, 0.98)], CONFIG).override


@pytest.mark.parametrize(
    ("records", "failures", "override"),
    [
        (4, 2, True),  # p = 0.5 at support 4: sqrt(0.25 / 4) = 0.25
        (6, 3, True),  # sqrt(0.25 / 6) = 0.204
        (3, 1, False),  # p = 1/3 at support 3: sqrt((2/9) / 3) = 0.272
        (3, 0, True),
    ],
)
def test_conflict_from_real_evidence(records: int, failures: int, override: bool) -> None:
    """The base choice always failed, so it scores 0.1 and only the conflict rule can stop c2."""
    other = tries(records - failures, 1.0, of=records, weight=1.0)
    decision = contest(tries(0, 1.0), 1.0, other)
    assert decision.margin > 0.08
    assert decision.override is override
    assert decision.fallback_reason is (None if override else FallbackReason.CONFLICT)


def test_an_unsupported_top_scorer_is_ignored() -> None:
    decision = decide([scored(1, 1.0), scored(2, 1.2), scored(3, 2.0, 2.9)], CONFIG)
    assert decision.selected_candidate_id == decision.winner_candidate_id == "c2"
    assert decision.margin == pytest.approx(0.2)


def test_ties_go_to_the_lower_rank_in_any_input_order() -> None:
    tied = [scored(1, 1.0), scored(2, 1.3), scored(3, 1.3), scored(4, 1.2)]
    for order in itertools.permutations(tied):
        assert decide(order, CONFIG).selected_candidate_id == "c2"
    level = [scored(1, 1.3), scored(2, 1.3)]
    for order in itertools.permutations(level):
        assert decide(order, CONFIG).winner_candidate_id == "c1"


def test_thresholds_come_from_the_config() -> None:
    pair = [scored(1, 1.0), scored(2, 1.3, 5.0, 0.2)]
    for change in ({"min_support": 5.5}, {"min_margin": 0.31}, {"max_conflict": 0.19}):
        assert not decide(pair, dataclasses.replace(CONFIG, **change)).override, change


def test_distant_evidence_abstains() -> None:
    """Sixteen records of weight 0.1 are support 1.6, however well they went."""
    decision = contest(tries(0, 1.0, of=16, weight=0.1), 0.65, tries(16, 1.0, of=16, weight=0.1))
    assert decision.selected_candidate_id == "c1"
    assert decision.fallback_reason is FallbackReason.LOW_SUPPORT
