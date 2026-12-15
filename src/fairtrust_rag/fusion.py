
"""Reciprocal Rank Fusion for hybrid retrieval."""

import math

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

from .models import Chunk, SearchResult


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[SearchResult]],
    top_k: int = 5,
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> List[SearchResult]:
    """Combine multiple retrieval rankings using weighted RRF.

    Original retrieval scores are not directly combined.
    Only document ranking positions contribute to fusion.
    """

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer")

    ranking_count = len(rankings)

    # Assign equal importance to each retriever by default.
    if weights is None:
        weights = [1.0] * ranking_count

    else:
        weights = list(weights)

    if len(weights) != ranking_count:
        raise ValueError(
            "Number of weights must match number of rankings"
        )

    for weight in weights:

        if (
            not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError(
                "Weights must be finite and non-negative"
            )

    if not rankings:
        return []

    if not any(weight > 0 for weight in weights):
        raise ValueError(
            "At least one weight must be positive"
        )

    fused_scores: Dict[str, float] = defaultdict(float)

    chunks: Dict[str, Chunk] = {}

    for ranking, weight in zip(rankings, weights):

        if weight == 0:
            continue

        seen_ids = set()

        rank = 0

        for result in ranking:

            chunk = result.chunk

            chunk_id = chunk.chunk_id

            # Prevent duplicate entries within one ranking
            # from artificially increasing the fused score.
            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)

            rank += 1

            if chunk_id not in chunks:

                chunks[chunk_id] = chunk

            elif chunks[chunk_id] != chunk:

                raise ValueError(
                    f"Inconsistent chunk data: {chunk_id}"
                )

            contribution = weight / (k + rank)

            fused_scores[chunk_id] += contribution

            if not math.isfinite(fused_scores[chunk_id]):
                raise ValueError(
                    "Non-finite fused score"
                )

    results = [
        SearchResult(
            chunk=chunks[chunk_id],
            score=score,
        )
        for chunk_id, score in fused_scores.items()
        if score > 0
    ]

    # Deterministic ranking when fused scores are equal.
    results.sort(
        key=lambda result: (
            -result.score,
            result.chunk.chunk_id,
        )
    )

    return results[:top_k]


class ReciprocalRankFusion:
    """Reusable weighted rank-fusion component."""

    def __init__(
        self,
        k: int = 60,
        top_k: int = 5,
        weights: Optional[Sequence[float]] = None,
    ) -> None:

        if (
            isinstance(k, bool)
            or not isinstance(k, int)
            or k <= 0
        ):
            raise ValueError(
                "k must be a positive integer"
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )

        self.k = k

        self.top_k = top_k

        self.weights = (
            list(weights)
            if weights is not None
            else None
        )

    def fuse(
        self,
        rankings: Sequence[Sequence[SearchResult]],
    ) -> List[SearchResult]:
        """Fuse independent retrieval rankings."""

        return reciprocal_rank_fusion(
            rankings=rankings,
            top_k=self.top_k,
            k=self.k,
            weights=self.weights,
        )
