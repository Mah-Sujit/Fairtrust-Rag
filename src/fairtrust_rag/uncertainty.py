
"""Uncertainty features for future statistical calibration."""

import math

from dataclasses import dataclass
from typing import Optional

from .models import TrustReport


def valid_number(value) -> bool:

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def valid_unit(value) -> bool:

    return (
        valid_number(value)
        and 0.0 <= value <= 1.0
    )


@dataclass(frozen=True)
class UncertaintyFeatures:

    best_semantic_score: Optional[float] = None
    mean_semantic_score: Optional[float] = None
    semantic_margin: Optional[float] = None

    best_reranker_logit: Optional[float] = None
    reranker_logit_margin: Optional[float] = None

    minimum_claim_support: Optional[float] = None
    mean_claim_support: Optional[float] = None
    unsupported_claim_fraction: Optional[float] = None

    citation_precision: Optional[float] = None
    citation_coverage: Optional[float] = None
    conflict_score: Optional[float] = None

    retrieval_uncertainty: Optional[float] = None
    claim_uncertainty: Optional[float] = None

    evidence_count: int = 0
    claim_count: int = 0
    retrieval_attempts: int = 1

    calibrated: bool = False


class UncertaintyEstimator:

    def estimate(
        self,
        report: TrustReport,
    ) -> UncertaintyFeatures:

        semantic = sorted(
            [
                item.score
                for item in report.retrieved
                if valid_unit(item.score)
            ],
            reverse=True,
        )

        neural = sorted(
            [
                item.reranker_score
                for item in report.retrieved
                if valid_number(item.reranker_score)
            ],
            reverse=True,
        )

        support = [
            item.support_score
            for item in report.claims
            if valid_unit(item.support_score)
        ]

        unsupported = (
            sum(
                item.status != "supported"
                for item in report.claims
            ) / len(report.claims)
            if report.claims
            else None
        )

        best_semantic = (
            semantic[0] if semantic else None
        )

        minimum_support = (
            min(support) if support else None
        )

        if not report.claims:

            claim_uncertainty = None

        elif (
            unsupported
            or len(support) != len(report.claims)
        ):

            claim_uncertainty = 1.0

        else:

            claim_uncertainty = (
                1.0 - minimum_support
                if minimum_support is not None
                else None
            )

        citation_evaluated = bool(
            report.citation_verifications
        )

        return UncertaintyFeatures(
            best_semantic_score=best_semantic,

            mean_semantic_score=(
                sum(semantic) / len(semantic)
                if semantic else None
            ),

            semantic_margin=(
                semantic[0] - semantic[1]
                if len(semantic) >= 2 else None
            ),

            best_reranker_logit=(
                neural[0] if neural else None
            ),

            reranker_logit_margin=(
                neural[0] - neural[1]
                if len(neural) >= 2 else None
            ),

            minimum_claim_support=minimum_support,

            mean_claim_support=(
                sum(support) / len(support)
                if support else None
            ),

            unsupported_claim_fraction=unsupported,

            citation_precision=(
                report.citation_precision
                if citation_evaluated
                and valid_unit(report.citation_precision)
                else None
            ),

            citation_coverage=(
                report.citation_coverage
                if citation_evaluated
                and valid_unit(report.citation_coverage)
                else None
            ),

            conflict_score=(
                report.conflict_score
                if report.retrieved
                and valid_unit(report.conflict_score)
                else None
            ),

            retrieval_uncertainty=(
                1.0 - best_semantic
                if best_semantic is not None
                else None
            ),

            claim_uncertainty=claim_uncertainty,

            evidence_count=len(report.retrieved),

            claim_count=len(report.claims),

            retrieval_attempts=report.retrieval_attempts,

            calibrated=False,
        )
