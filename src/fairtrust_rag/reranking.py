
"""Cross-encoder passage reranking."""

import math

from dataclasses import replace
from typing import Any, List, Optional, Sequence

from .models import SearchResult


class CrossEncoderReranker:
    """Rank retrieved passages using joint query-passage inference."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        batch_size: int = 16,
        minimum_score: Optional[float] = None,
        cross_encoder: Optional[Any] = None,
    ) -> None:

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError(
                "batch_size must be a positive integer"
            )

        if minimum_score is not None:
            if not math.isfinite(minimum_score):
                raise ValueError(
                    "minimum_score must be finite"
                )

        if cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder
                from torch.nn import Identity
            except ImportError as exc:
                raise RuntimeError(
                    'Reranking requires: '
                    'pip install -e ".[semantic]"'
                ) from exc

            cross_encoder = CrossEncoder(
                model_name,
                activation_fn=Identity(),
            )

        self.model_name = model_name
        self.batch_size = batch_size
        self.minimum_score = minimum_score
        self.model = cross_encoder

    def rerank(
        self,
        question: str,
        evidence: Sequence[SearchResult],
        top_k: int = 3,
    ) -> List[SearchResult]:
        """Return evidence ranked by neural relevance."""

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )

        if not question.strip() or not evidence:
            return []

        candidates = [
            item
            for item in evidence
            if item.chunk.text.strip()
        ]

        if not candidates:
            return []

        pairs = [
            (question, item.chunk.text)
            for item in candidates
        ]

        predictions = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        if hasattr(predictions, "tolist"):
            predictions = predictions.tolist()

        if not isinstance(predictions, (list, tuple)):
            raise ValueError(
                "Expected a sequence of reranker scores"
            )

        if len(predictions) != len(candidates):
            raise ValueError(
                "Reranker returned an incorrect score count"
            )

        ranked = []

        for item, prediction in zip(
            candidates,
            predictions,
        ):

            # Accept scalar scores or single-value rows.
            if isinstance(prediction, (list, tuple)):
                if len(prediction) != 1:
                    raise ValueError(
                        "Expected one score per passage"
                    )

                prediction = prediction[0]

            try:
                score = float(prediction)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "Invalid reranker score"
                ) from exc

            if not math.isfinite(score):
                raise ValueError(
                    "Reranker score must be finite"
                )

            if (
                self.minimum_score is not None
                and score < self.minimum_score
            ):
                continue

            # Keep cosine, BM25 and RRF scores unchanged.
            ranked.append(
                replace(
                    item,
                    reranker_score=score,
                )
            )

        ranked.sort(
            key=lambda item: (
                -item.reranker_score,
                -item.score,
                item.chunk.chunk_id,
            )
        )

        return ranked[:top_k]
