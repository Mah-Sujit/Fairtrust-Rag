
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
    """Calculate heuristic risk with mandatory claim-support checks."""

    # Safety gate 1: Missing answer or evidence.
    if not retrieved or not claims or not answer.text.strip():
        return 1.0

    # Safety gate 2: Unsupported or contradicted claims.
    if any(claim.status != "supported" for claim in claims):
        return 1.0

    retrieved_ids = {
        item.chunk.chunk_id for item in retrieved
    }

    # Safety gate 3: Every supported claim must reference
    # evidence that was actually retrieved.
    if any(
        claim.evidence_chunk_id not in retrieved_ids
        for claim in claims
    ):
        return 1.0

    # Retrieval risk.
    best_score = retrieved[0].score

    retrieval_risk = 1.0 - min(
        1.0,
        best_score / max(minimum_retrieval_score, 1e-9),
    )

    # Unsupported-claim risk.
    unsupported_risk = (
        sum(
            claim.status != "supported"
            for claim in claims
        ) / len(claims)
    )

    # Citation risk.
    # Estimate how many supported claims reference
    # evidence included in the answer's citations.
    cited_ids = set(answer.citations) & retrieved_ids

    cited_claims = sum(
        claim.evidence_chunk_id in cited_ids
        for claim in claims
    )

    citation_coverage = cited_claims / len(claims)
    citation_risk = 1.0 - citation_coverage

    # Weighted risk calculation.
    risk = (
        weights["retrieval"] * retrieval_risk
        + weights["unsupported_claims"] * unsupported_risk
        + weights["citation"] * citation_risk
    )

    if not math.isfinite(risk):
        return 1.0

    return max(0.0, min(1.0, risk))


def apply_safety_gates(
    risk: float,
    evidence_sufficient: bool,
    conflict_score: float = 0.0,
) -> float:
    """Apply mandatory evidence gates to the reported risk."""

    if not evidence_sufficient:
        return 1.0

    if not math.isfinite(risk):
        return 1.0

    return max(0.0, min(1.0, max(risk, conflict_score)))


def decide(
    risk: float,
    maximum_answer_risk: float,
    evidence_sufficient: bool = True,
    conflict_detected: bool = False,
) -> Tuple[str, str]:
    """Determine whether the system should answer or abstain."""

    if not evidence_sufficient:
        return (
            "abstain",
            "No retrieved passage met the minimum relevance threshold.",
        )

    if conflict_detected:
        return (
            "show_conflict",
            "Retrieved evidence contains a high-confidence contradiction; "
            "a definitive answer has been withheld.",
        )

    # Mandatory rejection of invalid or maximum-risk answers.
    if not math.isfinite(risk) or risk >= 1.0:
        return (
            "abstain",
            "The answer failed mandatory reliability checks.",
        )

    if risk <= maximum_answer_risk:
        return (
            "answer",
            "Retrieved evidence supports the answer within "
            "the configured risk limit.",
        )

    return (
        "abstain",
        "The available evidence does not support "
        "a sufficiently reliable answer.",
    )
