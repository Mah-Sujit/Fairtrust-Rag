
"""Claim extraction and evidence verification."""

import math
import re

from typing import (
    Any,
    List,
    Optional,
    Sequence,
    Set,
)

from .models import (
    ClaimVerification,
    SearchResult,
)


WORDS = re.compile(r"[a-z0-9]+")


STOP_WORDS = {
    "a", "an", "and", "are", "as",
    "at", "be", "by", "for", "from",
    "has", "in", "is", "it", "of",
    "on", "or", "that", "the", "to",
    "was",
}


def _terms(text: str) -> Set[str]:
    """Extract meaningful lexical terms."""

    return {
        word
        for word in WORDS.findall(text.lower())
        if word not in STOP_WORDS
    }


def extract_claims(answer: str) -> List[str]:
    """Extract sentence-level factual claims."""

    if not answer.strip():
        return []

    return [
        item.strip()
        for item in re.split(
            r"(?<=[.!?])\s+|;\s+",
            answer.strip(),
        )
        if item.strip()
    ]


class LexicalEvidenceVerifier:
    """Deterministic lexical verification baseline.

    This implementation is intended for lightweight
    regression testing and baseline experiments.
    """

    def __init__(
        self,
        minimum_support: float = 0.18,
    ) -> None:

        if not 0 <= minimum_support <= 1:
            raise ValueError(
                "minimum_support must be between 0 and 1"
            )

        self.minimum_support = minimum_support

    def verify(
        self,
        claims: Sequence[str],
        evidence: Sequence[SearchResult],
    ) -> List[ClaimVerification]:

        output = []

        for claim in claims:

            claim_terms = _terms(claim)

            if not claim_terms or not evidence:

                output.append(
                    ClaimVerification(
                        claim=claim,
                        status="insufficient_evidence",
                        support_score=0.0,
                        evidence_chunk_id=None,
                    )
                )

                continue

            candidates = []

            for result in evidence:

                evidence_terms = _terms(
                    result.chunk.text
                )

                if not evidence_terms:
                    continue

                overlap = len(
                    claim_terms & evidence_terms
                )

                score = (
                    overlap / len(claim_terms)
                )

                candidates.append(
                    (
                        score,
                        result.chunk.chunk_id,
                    )
                )

            best_score, best_chunk = max(
                candidates,
                default=(0.0, None),
            )

            supported = (
                best_chunk is not None
                and best_score > 0.0
                and best_score >= self.minimum_support
            )

            output.append(
                ClaimVerification(
                    claim=claim,

                    status=(
                        "supported"
                        if supported
                        else "insufficient_evidence"
                    ),

                    support_score=best_score,

                    evidence_chunk_id=(
                        best_chunk
                        if supported
                        else None
                    ),
                )
            )

        return output


class NLIEvidenceVerifier:
    """Contradiction-aware natural language inference verifier."""

    # Label ordering for the configured DeBERTa NLI model.
    CONTRADICTION_INDEX = 0
    ENTAILMENT_INDEX = 1
    NEUTRAL_INDEX = 2

    def __init__(
        self,
        model_name: str = (
            "cross-encoder/nli-deberta-v3-small"
        ),
        minimum_confidence: float = 0.50,
        cross_encoder: Optional[Any] = None,
    ) -> None:

        if not 0 <= minimum_confidence <= 1:
            raise ValueError(
                "minimum_confidence must be between 0 and 1"
            )

        if cross_encoder is None:

            try:
                from sentence_transformers import CrossEncoder

            except ImportError as exc:

                raise RuntimeError(
                    'NLI verification requires: '
                    'pip install -e ".[semantic]"'
                ) from exc

            cross_encoder = CrossEncoder(
                model_name
            )

        self.model_name = model_name

        self.minimum_confidence = (
            minimum_confidence
        )

        self.model = cross_encoder

    @staticmethod
    def _probabilities(
        logits: Sequence[float],
    ) -> List[float]:
        """Convert three finite NLI logits into probabilities."""

        values = [
            float(value)
            for value in logits
        ]

        if len(values) != 3:
            raise ValueError(
                "Expected exactly three NLI logits"
            )

        if any(
            not math.isfinite(value)
            for value in values
        ):
            raise ValueError(
                "NLI logits must be finite"
            )

        peak = max(values)

        exponentials = [
            math.exp(value - peak)
            for value in values
        ]

        total = sum(exponentials)

        return [
            value / total
            for value in exponentials
        ]

    @staticmethod
    def _sentences(text: str) -> List[str]:
        """Split evidence into non-empty sentences."""

        return [
            sentence.strip()

            for sentence in re.split(
                r"(?<=[.!?])\s+",
                text,
            )

            if sentence.strip()
        ]

    @staticmethod
    def _insufficient(
        claim: str,
        support_score: float = 0.0,
    ) -> ClaimVerification:
        """Create an insufficient-evidence result."""

        return ClaimVerification(
            claim=claim,
            status="insufficient_evidence",
            support_score=support_score,
            evidence_chunk_id=None,
        )

    def verify(
        self,
        claims: Sequence[str],
        evidence: Sequence[SearchResult],
    ) -> List[ClaimVerification]:
        """Verify claims against all retrieved evidence sentences."""

        output = []

        # Build evidence premises once for all claims.
        premises = []

        for result in evidence:

            sentences = self._sentences(
                result.chunk.text
            )

            premises.extend(
                (
                    sentence,
                    result.chunk.chunk_id,
                )

                for sentence in sentences
            )

        for claim in claims:

            # Safety gate 1:
            # Reject empty claims and empty evidence.
            if not claim.strip() or not premises:

                output.append(
                    self._insufficient(claim)
                )

                continue

            # Construct premise-hypothesis pairs.
            pairs = [
                (sentence, claim)

                for sentence, _ in premises
            ]

            predictions = self.model.predict(
                pairs
            )

            # Safety gate 2:
            # Reject incomplete model predictions.
            try:

                if len(predictions) != len(premises):

                    output.append(
                        self._insufficient(claim)
                    )

                    continue

                candidates = []

                for (
                    (_, chunk_id),
                    scores,
                ) in zip(
                    premises,
                    predictions,
                ):

                    probabilities = (
                        self._probabilities(scores)
                    )

                    candidates.append(
                        (
                            probabilities,
                            chunk_id,
                        )
                    )

            except (
                ValueError,
                TypeError,
                OverflowError,
            ):

                output.append(
                    self._insufficient(claim)
                )

                continue

            if not candidates:

                output.append(
                    self._insufficient(claim)
                )

                continue

            # Find the strongest supporting evidence.
            support_score, support_chunk = max(
                (
                    probabilities[
                        self.ENTAILMENT_INDEX
                    ],
                    chunk_id,
                )

                for probabilities, chunk_id
                in candidates
            )

            # Find the strongest contradictory evidence.
            contradiction_score, contradiction_chunk = max(
                (
                    probabilities[
                        self.CONTRADICTION_INDEX
                    ],
                    chunk_id,
                )

                for probabilities, chunk_id
                in candidates
            )

            # Safety gate 3:
            # Contradictions take priority over support.
            if (
                contradiction_score
                >= self.minimum_confidence
            ):

                status = "contradicted"

                evidence_chunk_id = (
                    contradiction_chunk
                )

            elif (
                support_score
                >= self.minimum_confidence
            ):

                status = "supported"

                evidence_chunk_id = support_chunk

            else:

                status = "insufficient_evidence"

                evidence_chunk_id = None

            output.append(
                ClaimVerification(
                    claim=claim,

                    status=status,

                    support_score=support_score,

                    evidence_chunk_id=(
                        evidence_chunk_id
                    ),
                )
            )

        return output
