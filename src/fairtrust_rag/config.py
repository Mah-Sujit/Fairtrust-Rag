
"""Configuration loading and validation."""

import json
import math

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Union


@dataclass(frozen=True)
class Settings:

    # Document ingestion.
    chunk_size: int = 500
    chunk_overlap: int = 80

    # Embeddings.
    embedding_provider: str = "hashing"
    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dimensions: int = 384

    # Retrieval.
    top_k: int = 3
    retrieval_mode: str = "semantic"
    hybrid_candidate_k: int = 10
    rrf_k: int = 60
    minimum_retrieval_score: float = 0.08

    # Retrieval retry.
    retrieval_retry_enabled: bool = False
    retry_top_k: int = 8

    # Claim verification.
    verification_provider: str = "lexical"
    verification_model: str = (
        "cross-encoder/nli-deberta-v3-small"
    )
    minimum_nli_confidence: float = 0.50
    minimum_claim_support: float = 0.18

    # Conflict detection.
    conflict_detection_enabled: bool = False
    minimum_conflict_confidence: float = 0.80
    minimum_conflict_overlap: float = 0.20
    maximum_conflict_pairs: int = 100

    # Citation verification.
    citation_verification_enabled: bool = True

    # Answer generation.
    generation_provider: str = "extractive"
    ollama_model: str = "llama3.2:3b"
    ollama_url: str = "http://localhost:11434"
    ollama_timeout_seconds: int = 120

    # Risk control.
    maximum_answer_risk: float = 0.55

    risk_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "retrieval": 0.35,
            "unsupported_claims": 0.55,
            "citation": 0.10,
        }
    )

    # Cross-encoder reranking.
    reranking_enabled: bool = False

    reranker_model: str = (
        "cross-encoder/ms-marco-MiniLM-L6-v2"
    )

    reranker_candidate_k: int = 20
    reranker_batch_size: int = 16

    # Raw model-logit threshold.
    # None disables filtering before calibration.
    minimum_reranker_score: Optional[float] = None

    def __post_init__(self) -> None:
        """Validate configuration parameters."""

        positive_integers = {
            "chunk_size": self.chunk_size,
            "embedding_dimensions": self.embedding_dimensions,
            "top_k": self.top_k,
            "hybrid_candidate_k": self.hybrid_candidate_k,
            "rrf_k": self.rrf_k,
            "retry_top_k": self.retry_top_k,
            "maximum_conflict_pairs": self.maximum_conflict_pairs,
            "ollama_timeout_seconds": self.ollama_timeout_seconds,
            "reranker_candidate_k": self.reranker_candidate_k,
            "reranker_batch_size": self.reranker_batch_size,
        }

        for name, value in positive_integers.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        if (
            isinstance(self.chunk_overlap, bool)
            or not isinstance(self.chunk_overlap, int)
            or not 0 <= self.chunk_overlap < self.chunk_size
        ):
            raise ValueError(
                "chunk_overlap must be between 0 and chunk_size"
            )

        if self.embedding_provider not in {
            "hashing",
            "sentence_transformers",
        }:
            raise ValueError(
                "embedding_provider must be "
                "'hashing' or 'sentence_transformers'"
            )

        if self.retrieval_mode not in {
            "semantic",
            "bm25",
            "hybrid",
        }:
            raise ValueError(
                "retrieval_mode must be "
                "'semantic', 'bm25', or 'hybrid'"
            )

        if self.retry_top_k < self.top_k:
            raise ValueError(
                "retry_top_k must be at least top_k"
            )

        if self.verification_provider not in {
            "lexical",
            "nli",
        }:
            raise ValueError(
                "verification_provider must be 'lexical' or 'nli'"
            )

        if self.generation_provider not in {
            "extractive",
            "ollama",
        }:
            raise ValueError(
                "generation_provider must be 'extractive' or 'ollama'"
            )

        bounded_values = {
            "minimum_retrieval_score": self.minimum_retrieval_score,
            "minimum_nli_confidence": self.minimum_nli_confidence,
            "minimum_claim_support": self.minimum_claim_support,
            "minimum_conflict_confidence": self.minimum_conflict_confidence,
            "minimum_conflict_overlap": self.minimum_conflict_overlap,
            "maximum_answer_risk": self.maximum_answer_risk,
        }

        for name, value in bounded_values.items():
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"{name} must be between 0 and 1"
                )

        expected_weights = {
            "retrieval",
            "unsupported_claims",
            "citation",
        }

        if set(self.risk_weights) != expected_weights:
            raise ValueError(
                "risk_weights must contain retrieval, "
                "unsupported_claims and citation"
            )

        if any(
            not math.isfinite(weight) or weight < 0
            for weight in self.risk_weights.values()
        ):
            raise ValueError(
                "risk_weights must be finite and non-negative"
            )

        if abs(sum(self.risk_weights.values()) - 1.0) > 1e-6:
            raise ValueError(
                "risk_weights must sum to 1"
            )

        # Reranking validation.
        if not isinstance(self.reranking_enabled, bool):
            raise ValueError(
                "reranking_enabled must be a boolean"
            )

        if (
            not isinstance(self.reranker_model, str)
            or not self.reranker_model.strip()
        ):
            raise ValueError(
                "reranker_model cannot be empty"
            )

        if self.reranking_enabled:
            if self.reranker_candidate_k < self.top_k:
                raise ValueError(
                    "reranker_candidate_k must be at least top_k"
                )

            if (
                self.retrieval_retry_enabled
                and self.reranker_candidate_k < self.retry_top_k
            ):
                raise ValueError(
                    "reranker_candidate_k must be at least retry_top_k"
                )

        if self.minimum_reranker_score is not None:
            if (
                isinstance(self.minimum_reranker_score, bool)
                or not isinstance(
                    self.minimum_reranker_score,
                    (int, float),
                )
                or not math.isfinite(self.minimum_reranker_score)
            ):
                raise ValueError(
                    "minimum_reranker_score must be finite or None"
                )

    @classmethod
    def from_json(
        cls,
        path: Union[str, Path],
    ) -> "Settings":
        """Load settings from JSON."""

        with Path(path).open(encoding="utf-8") as handle:
            return cls(**json.load(handle))
