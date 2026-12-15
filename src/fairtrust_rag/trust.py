
"""Risk scoring and selective-answering policy."""

import math

from typing import Mapping, Sequence, Tuple

from .models import (
    ClaimVerification,
    GeneratedAnswer,
    SearchResult,
)


def calculate_risk(
    retrieved: Sequence[SearchResult],
    claims: Sequence[ClaimVerification],
    answer: GeneratedAnswer,
    minimum_retrieval_score: float,
    weights: Mapping[str, float],
) -> float:
    """Calculate heuristic risk with mandatory reliability checks.

    Retrieval scores are interpreted as semantic similarity.
    BM25 and RRF scores are used for ranking only.
    """

    # Safety gate 1: Missing answer or evidence.
    if (
        not retrieved
        or not claims
        or not answer.text.strip()
    ):
        return 1.0

    # Safety gate 2: Unsupported or contradicted claims.
    if any(
        claim.status != "supported"
        for claim in claims
    ):
        return 1.0

    retrieved_ids = {
        item.chunk.chunk_id
        for item in retrieved
    }

    # Safety gate 3: Every supported claim must reference
    # evidence that was actually retrieved.
    if any(
        claim.evidence_chunk_id not in retrieved_ids
        for claim in claims
    ):
        return 1.0

    # Safety gate 4: Validate semantic retrieval scores.
    semantic_scores = [
        item.score
        for item in retrieved
    ]

    if any(
        not math.isfinite(score)
        or not 0.0 <= score <= 1.0
        for score in semantic_scores
    ):
        return 1.0

    # Validate the configured retrieval threshold.
    if (
        not math.isfinite(minimum_retrieval_score)
        or not 0.0 <= minimum_retrieval_score <= 1.0
    ):
        return 1.0

    # Safety gate 5: Validate risk weights.
    required_weights = {
        "retrieval",
        "unsupported_claims",
        "citation",
    }

    if set(weights) != required_weights:
        return 1.0

    if any(
        not math.isfinite(weight)
        or weight < 0.0
        for weight in weights.values()
    ):
        return 1.0

    if abs(sum(weights.values()) - 1.0) > 1e-6:
        return 1.0

    # Stage 1: Retrieval risk.
    #
    # Hybrid results are ordered by RRF, not necessarily
    # by semantic similarity. Use the highest semantic
    # score independently of ranking position.
    best_score = max(semantic_scores)

    retrieval_risk = 1.0 - min(
        1.0,
        best_score / max(
            minimum_retrieval_score,
            1e-9,
        ),
    )

    # Stage 2: Unsupported-claim risk.
    unsupported_risk = (
        sum(
            claim.status != "supported"
            for claim in claims
        )
        / len(claims)
    )

    # Stage 3: Citation risk.
    #
    # Only count citations that reference retrieved
    # evidence.
    cited_ids = (
        set(answer.citations)
        & retrieved_ids
    )

    cited_claims = sum(
        claim.evidence_chunk_id in cited_ids
        for claim in claims
    )

    citation_coverage = (
        cited_claims / len(claims)
    )

    citation_risk = (
        1.0 - citation_coverage
    )

    # Stage 4: Weighted risk calculation.
    risk = (
        weights["retrieval"]
        * retrieval_risk

        + weights["unsupported_claims"]
        * unsupported_risk

        + weights["citation"]
        * citation_risk
    )

    # Reject invalid numerical values.
    if not math.isfinite(risk):
        return 1.0

    # Keep risk within the supported range.
    return max(
        0.0,
        min(1.0, risk),
    )


def apply_safety_gates(
    risk: float,
    evidence_sufficient: bool,
    conflict_score: float = 0.0,
) -> float:
    """Apply mandatory evidence and numerical safety gates."""

    # Insufficient evidence always produces maximum risk.
    if not evidence_sufficient:
        return 1.0

    # Reject invalid risk values.
    if (
        not math.isfinite(risk)
        or not 0.0 <= risk <= 1.0
    ):
        return 1.0

    # Reject invalid contradiction scores.
    if (
        not math.isfinite(conflict_score)
        or not 0.0 <= conflict_score <= 1.0
    ):
        return 1.0

    # Contradiction confidence establishes a risk floor.
    combined_risk = max(
        risk,
        conflict_score,
    )

    return max(
        0.0,
        min(1.0, combined_risk),
    )


def decide(
    risk: float,
    maximum_answer_risk: float,
    evidence_sufficient: bool = True,
    conflict_detected: bool = False,
) -> Tuple[str, str]:
    """Determine whether the system should answer or abstain."""

    # Priority 1: Insufficient retrieved evidence.
    if not evidence_sufficient:

        return (
            "abstain",
            "No retrieved passage met the "
            "minimum relevance threshold.",
        )

    # Priority 2: Invalid risk configuration or score.
    if (
        not math.isfinite(maximum_answer_risk)
        or not 0.0 <= maximum_answer_risk <= 1.0
        or not math.isfinite(risk)
        or not 0.0 <= risk <= 1.0
    ):

        return (
            "abstain",
            "The system encountered an invalid "
            "risk assessment.",
        )

    # Priority 3: Conflicting evidence.
    if conflict_detected:

        return (
            "show_conflict",
            "Retrieved evidence contains a high-confidence "
            "contradiction; a definitive answer has been withheld.",
        )

    # Priority 4: Mandatory reliability rejection.
    #
    # Maximum-risk answers must never be accepted,
    # even if maximum_answer_risk is configured as 1.0.
    if risk >= 1.0:

        return (
            "abstain",
            "The answer failed mandatory "
            "reliability checks.",
        )

    # Priority 5: Accept sufficiently reliable answers.
    if risk <= maximum_answer_risk:

        return (
            "answer",
            "Retrieved evidence supports the answer "
            "within the configured risk limit.",
        )

    # Priority 6: Reject answers exceeding the risk limit.
    return (
        "abstain",
        "The available evidence does not support "
        "a sufficiently reliable answer.",
    )
