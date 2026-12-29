"""The deterministic memory critic: scores, override and fallback."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from episodic_memory.core.config import MemoryConfig
from episodic_memory.core.types import Candidate, Evidence, FallbackReason, ScoredCandidate

COMPARISON_TOLERANCE: Final = 1e-9  # rounding only; exact thresholds permit an override


@dataclass(frozen=True, slots=True)
class CriticDecision:
    """The critic's choice and the numbers behind it."""

    base_candidate_id: str
    selected_candidate_id: str
    winner_candidate_id: str | None
    override: bool
    fallback_reason: FallbackReason | None
    support: float
    margin: float
    uncertainty: float | None


def score_candidate(
    candidate: Candidate, evidence: Evidence, config: MemoryConfig
) -> ScoredCandidate:
    """Combine the base score with the remembered return and failure risk."""
    remembered_return = failure_risk = 0.0
    uncertainty = None
    support = evidence.total_weight
    if support > 0:
        records = evidence.records
        returns = math.fsum(r.weight * min(max(r.return_value, 0.0), 1.0) for r in records)
        remembered_return = returns / support
        failure_risk = math.fsum(r.weight for r in records if not r.succeeded) / support
        # The roots are taken separately so that a tiny support cannot overflow the ratio.
        uncertainty = math.sqrt(failure_risk * (1.0 - failure_risk)) / math.sqrt(support)

    final_score = candidate.base_score
    if config.critic_mode != "risk_only":
        final_score += config.return_weight * remembered_return
    if config.critic_mode != "return_only":
        final_score -= config.risk_weight * failure_risk
    return ScoredCandidate(
        candidate=candidate,
        evidence=evidence,
        remembered_return=remembered_return,
        failure_risk=failure_risk,
        support=support,
        uncertainty=uncertainty,
        final_score=final_score,
    )


def decide(scored: Sequence[ScoredCandidate], config: MemoryConfig) -> CriticDecision:
    """Pick the memory winner, or fall back to the base choice with a reason."""
    base = min(scored, key=lambda s: s.candidate.base_rank)
    if not config.uses_memory:
        return _decision(base, None, FallbackReason.MEMORY_DISABLED)

    supported = [s for s in scored if _is_supported(s, config)]
    if not supported:
        return _decision(base, None, FallbackReason.LOW_SUPPORT)

    best = max(s.final_score for s in supported)
    winner = min(
        (s for s in supported if s.final_score >= best - COMPARISON_TOLERANCE),
        key=lambda s: s.candidate.base_rank,
    )
    if winner is base:
        return _decision(base, winner, None)
    if not _is_supported(base, config):
        return _decision(base, winner, FallbackReason.BASE_LOW_SUPPORT)
    if winner.final_score - base.final_score < config.min_margin - COMPARISON_TOLERANCE:
        return _decision(base, winner, FallbackReason.LOW_MARGIN)
    if (
        winner.uncertainty is None
        or winner.uncertainty > config.max_conflict + COMPARISON_TOLERANCE
    ):
        return _decision(base, winner, FallbackReason.CONFLICT)
    return _decision(base, winner, None)


def _is_supported(scored: ScoredCandidate, config: MemoryConfig) -> bool:
    return scored.support >= config.min_support - COMPARISON_TOLERANCE


def _decision(
    base: ScoredCandidate, winner: ScoredCandidate | None, reason: FallbackReason | None
) -> CriticDecision:
    override = winner is not None and winner is not base and reason is None
    judged = base if winner is None else winner
    selected = judged if override else base
    return CriticDecision(
        base_candidate_id=base.candidate.candidate_id,
        selected_candidate_id=selected.candidate.candidate_id,
        winner_candidate_id=None if winner is None else winner.candidate.candidate_id,
        override=override,
        fallback_reason=reason,
        support=judged.support,
        margin=judged.final_score - base.final_score,
        uncertainty=judged.uncertainty,
    )
