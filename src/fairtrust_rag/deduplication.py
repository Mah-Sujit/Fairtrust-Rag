
"""Conservative semantic answer deduplication."""

import math
import re

from typing import List, Sequence

from .embeddings import Embedder
from .generation import AnswerGenerator
from .models import Chunk, GeneratedAnswer, SearchResult
from .verification import (
    NLIEvidenceVerifier,
    extract_claims,
)


NEGATION = re.compile(
    r"\b(?:not|no|never|neither|nor|without|cannot)\b"
    r"|n['’]t\b",
    re.IGNORECASE,
)

NUMBERS = re.compile(
    r"[-+]?\d+(?:[.,]\d+)*%?"
)

MODALITY = re.compile(
    r"\b(?:may|might|could|must|should|will|can|"
    r"possibly|probably|always|sometimes|only)\b",
    re.IGNORECASE,
)


def cosine_similarity(
    left: Sequence[float],
    right: Sequence[float],
) -> float:

    if len(left) != len(right) or not left:
        raise ValueError("Invalid embedding dimensions")

    if any(
        not math.isfinite(value)
        for vector in (left, right)
        for value in vector
    ):
        raise ValueError("Non-finite embedding")

    left_norm = math.sqrt(
        sum(value * value for value in left)
    )

    right_norm = math.sqrt(
        sum(value * value for value in right)
    )

    if not left_norm or not right_norm:
        return 0.0

    score = sum(
        a * b for a, b in zip(left, right)
    ) / (left_norm * right_norm)

    return max(-1.0, min(1.0, score))


class SemanticDeduplicator:

    def __init__(
        self,
        embedder: Embedder,
        verifier: NLIEvidenceVerifier,
        minimum_similarity: float = 0.90,
        minimum_entailment: float = 0.90,
    ) -> None:

        if not 0 < minimum_similarity <= 1:
            raise ValueError("Invalid similarity threshold")

        if not 0 < minimum_entailment <= 1:
            raise ValueError("Invalid entailment threshold")

        self.embedder = embedder
        self.verifier = verifier
        self.minimum_similarity = minimum_similarity
        self.minimum_entailment = minimum_entailment

    @staticmethod
    def _compatible(left: str, right: str) -> bool:

        if bool(NEGATION.search(left)) != bool(
            NEGATION.search(right)
        ):
            return False

        if sorted(NUMBERS.findall(left)) != sorted(
            NUMBERS.findall(right)
        ):
            return False

        if set(MODALITY.findall(left.lower())) != set(
            MODALITY.findall(right.lower())
        ):
            return False

        return True

    def _entails(
        self,
        premise: str,
        hypothesis: str,
    ) -> bool:

        evidence = SearchResult(
            chunk=Chunk(
                chunk_id="dedup_evidence",
                document_id="dedup_document",
                text=premise,
                source="internal",
            ),
            score=1.0,
        )

        verified = self.verifier.verify(
            [hypothesis],
            [evidence],
        )

        return (
            len(verified) == 1
            and verified[0].claim == hypothesis
            and verified[0].status == "supported"
            and verified[0].support_score
            >= self.minimum_entailment
        )

    def deduplicate(
        self,
        answer: GeneratedAnswer,
    ) -> GeneratedAnswer:

        claims = extract_claims(answer.text)

        mappings = answer.claim_citations

        # Preserve legacy or malformed answers.
        # The pipeline must handle their validation.
        if mappings is None:
            return answer

        if len(mappings) != len(claims):
            return answer

        if not claims or len(claims) == 1:
            return answer

        if any(not ids for ids in mappings):
            return answer

        mapped_ids = {
            citation
            for ids in mappings
            for citation in ids
        }

        if mapped_ids != set(answer.citations):
            return answer

        vectors = self.embedder.embed_many(claims)

        if len(vectors) != len(claims):
            raise ValueError("Embedding count mismatch")

        retained: List[int] = []

        for index, claim in enumerate(claims):

            duplicate = False

            for previous in retained:

                existing = claims[previous]

                if not self._compatible(
                    existing,
                    claim,
                ):
                    continue

                similarity = cosine_similarity(
                    vectors[previous],
                    vectors[index],
                )

                if similarity < self.minimum_similarity:
                    continue

                # Require mutual entailment.
                if (
                    self._entails(existing, claim)
                    and self._entails(claim, existing)
                ):
                    duplicate = True
                    break

            if not duplicate:
                retained.append(index)

        if len(retained) == len(claims):
            return answer

        answer_parts = []
        retained_mappings = []

        for index in retained:

            claim = claims[index]

            if not claim.endswith((".", "!", "?")):
                claim += "."

            answer_parts.append(claim)

            # Keep the retained claim's original citations.
            retained_mappings.append(
                list(mappings[index])
            )

        citations = list(dict.fromkeys(
            citation
            for ids in retained_mappings
            for citation in ids
        ))

        return GeneratedAnswer(
            text=" ".join(answer_parts),
            citations=citations,
            claim_citations=retained_mappings,
        )


class DeduplicatingAnswerGenerator(AnswerGenerator):
    """Optional wrapper for extractive experiments."""

    def __init__(
        self,
        generator: AnswerGenerator,
        deduplicator: SemanticDeduplicator,
    ) -> None:

        self.generator = generator
        self.deduplicator = deduplicator

    def generate(
        self,
        question: str,
        evidence: Sequence[SearchResult],
    ) -> GeneratedAnswer:

        answer = self.generator.generate(
            question,
            evidence,
        )

        # Do not hide unknown citations by deduplicating
        # an invalid answer before pipeline validation.
        known_ids = {
            item.chunk.chunk_id
            for item in evidence
        }

        if not set(answer.citations) <= known_ids:
            return answer

        return self.deduplicator.deduplicate(answer)
