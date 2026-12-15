
"""Conservative factual claim decomposition."""

import math
import re

from typing import List, Sequence

from .generation import AnswerGenerator
from .models import (
    Chunk,
    GeneratedAnswer,
    SearchResult,
)
from .verification import extract_claims


# Restrict candidate splits to clauses with an
# explicit subject and a simple finite verb.
CLAUSE = re.compile(
    r"(?:[A-Z][A-Za-z0-9'\-]*(?: "
    r"[A-Z][A-Za-z0-9'\-]*)*|"
    r"[Tt]he [A-Za-z0-9\- ]{1,50}) "
    r"(?:is|are|was|were|has|have) "
    r".+"
)

UNSAFE_SCOPE = re.compile(
    r"\b(?:if|unless|although|because|or|"
    r"neither|nor|not|never|without|"
    r"may|might|could|should|must|only|"
    r"believes?|claims?|says?|reports?)\b"
    r"|n['’]t\b",
    re.IGNORECASE,
)


def finish_sentence(text: str) -> str:

    text = text.strip()

    if text and not text.endswith((".", "!", "?")):
        text += "."

    return text


class AtomicClaimDecomposer:

    def __init__(
        self,
        verifier,
        minimum_confidence: float = 0.90,
    ) -> None:

        if not 0 < minimum_confidence <= 1:
            raise ValueError("Invalid entailment threshold")

        self.verifier = verifier
        self.minimum_confidence = minimum_confidence

    def _supported(
        self,
        claim: str,
        evidence: Sequence[SearchResult],
    ) -> bool:

        results = self.verifier.verify(
            [claim],
            evidence,
        )

        if len(results) != 1:
            return False

        result = results[0]

        valid_ids = {
            item.chunk.chunk_id
            for item in evidence
        }

        return (
            result.claim == claim
            and result.status == "supported"
            and result.evidence_chunk_id in valid_ids
            and math.isfinite(result.support_score)
            and self.minimum_confidence
            <= result.support_score
            <= 1.0
        )

    def split_claim(
        self,
        claim: str,
    ) -> List[str]:

        original = claim.strip()

        if not original:
            return []

        # Preserve questions, quoted assertions,
        # conditionals and uncertain statements.
        if (
            original.endswith("?")
            or '"' in original
            or UNSAFE_SCOPE.search(original)
        ):
            return [original]

        parts = re.split(
            r"\s*,?\s+and\s+",
            original,
            maxsplit=1,
        )

        if len(parts) != 2:
            return [original]

        left, right = [
            item.strip().rstrip(".")
            for item in parts
        ]

        if not (
            CLAUSE.fullmatch(left)
            and CLAUSE.fullmatch(right)
        ):
            return [original]

        if re.search(r"\band\b", right):
            return [original]

        candidates = [
            finish_sentence(left),
            finish_sentence(
                right[0].upper() + right[1:]
            ),
        ]

        # Check that the original statement supports
        # every proposed component.
        original_evidence = SearchResult(
            Chunk(
                "atomic_original",
                "atomic_document",
                original,
                "internal",
            ),
            1.0,
        )

        if not all(
            self._supported(
                candidate,
                [original_evidence],
            )
            for candidate in candidates
        ):
            return [original]

        return candidates

    def decompose(
        self,
        answer: GeneratedAnswer,
        evidence: Sequence[SearchResult],
    ) -> GeneratedAnswer:

        claims = extract_claims(answer.text)
        mappings = answer.claim_citations

        if mappings is None:
            return answer

        if len(claims) != len(mappings):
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

        evidence_by_id = {
            item.chunk.chunk_id: item
            for item in evidence
        }

        if not mapped_ids <= set(evidence_by_id):
            return answer

        new_claims = []
        new_mappings = []
        changed = False

        for claim, ids in zip(claims, mappings):

            parts = self.split_claim(claim)

            if len(parts) > 1:

                # Do not use decomposition to turn an
                # unsupported original claim into an
                # apparently supported answer.
                original_supported = all(
                    self._supported(
                        claim,
                        [evidence_by_id[citation]],
                    )
                    for citation in ids
                )

                parts_supported = all(
                    self._supported(
                        part,
                        [evidence_by_id[citation]],
                    )
                    for part in parts
                    for citation in ids
                )

                if not (
                    original_supported
                    and parts_supported
                ):
                    parts = [claim]
                else:
                    changed = True

            for part in parts:

                new_claims.append(
                    finish_sentence(part)
                )

                new_mappings.append(
                    list(ids)
                )

        if not changed:
            return answer

        text = " ".join(new_claims)

        # Ensure that reconstruction has not broken
        # the existing citation alignment convention.
        if extract_claims(text) != new_claims:
            return answer

        return GeneratedAnswer(
            text=text,
            citations=list(answer.citations),
            claim_citations=new_mappings,
        )


class AtomicAnswerGenerator(AnswerGenerator):

    def __init__(
        self,
        generator: AnswerGenerator,
        decomposer: AtomicClaimDecomposer,
    ) -> None:

        self.generator = generator
        self.decomposer = decomposer

    def generate(
        self,
        question: str,
        evidence: Sequence[SearchResult],
    ) -> GeneratedAnswer:

        answer = self.generator.generate(
            question,
            evidence,
        )

        return self.decomposer.decompose(
            answer,
            evidence,
        )
