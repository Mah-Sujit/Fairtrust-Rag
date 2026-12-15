
"""Experimental context-aware claim verification."""

import re

from .models import ClaimVerification
from .verification import NLIEvidenceVerifier


NAME_TOKEN = r"[A-Z][a-z]+(?:[-'’][A-Z]?[a-z]+)*"


NAMED_SUBJECT = re.compile(
    rf"^(?P<name>{NAME_TOKEN}"
    rf"(?:\s+{NAME_TOKEN}){{1,5}})"
    r"\s+(?:is|are|was|were|has|have|had)\b"
)


EXCLUDED_PREFIXES = {
    "the",
    "a",
    "an",
    "in",
    "during",
    "before",
    "after",
    "until",
    "as",
    "this",
    "that",
}


def words(text):

    return set(
        re.findall(
            r"[a-z]+",
            text.casefold(),
        )
    )


def named_subject(text):

    text = " ".join(text.split())

    match = NAMED_SUBJECT.match(text)

    if match is None:
        return None

    name = match.group("name")

    if name.split()[0].casefold() in EXCLUDED_PREFIXES:
        return None

    return name.casefold()


def different_explicit_subjects(premise, claim):

    premise_subject = named_subject(premise)

    claim_subject = named_subject(claim)

    # Uncertain entity alignment must not be
    # treated as evidence of different entities.
    if premise_subject is None or claim_subject is None:
        return False

    premise_terms = words(premise_subject)

    claim_terms = words(claim_subject)

    # Preserve possible aliases and shared names.
    if premise_terms & claim_terms:
        return False

    # Preserve cross-references between subjects.
    if premise_terms & words(claim):
        return False

    if claim_terms & words(premise):
        return False

    return True


class ContextualEvidenceVerifier(NLIEvidenceVerifier):

    """Experimental context-aware NLI verifier.

    Preserves evidence support requirements while
    filtering some contradictions involving different
    explicitly named subjects.
    """

    def verify(self, claims, evidence):

        output = []

        self.last_filtered_contradictions = 0

        premises = [
            (
                sentence,
                result.chunk.chunk_id,
            )

            for result in evidence

            for sentence in self._sentences(
                result.chunk.text
            )
        ]

        for claim in claims:

            if not claim.strip() or not premises:

                output.append(
                    self._insufficient(claim)
                )

                continue

            pairs = [
                (premise, claim)

                for premise, _ in premises
            ]

            predictions = self.model.predict(
                pairs
            )

            try:

                if len(predictions) != len(pairs):

                    raise ValueError(
                        "NLI prediction count mismatch"
                    )

                candidates = [
                    (
                        premise,
                        chunk_id,
                        self._probabilities(scores),
                    )

                    for (premise, chunk_id), scores

                    in zip(
                        premises,
                        predictions,
                    )
                ]

            except (
                ValueError,
                TypeError,
                OverflowError,
            ):

                output.append(
                    self._insufficient(claim)
                )

                continue

            # Identify strongest supporting evidence.
            support_score, support_chunk = max(
                (
                    probabilities[
                        self.ENTAILMENT_INDEX
                    ],
                    chunk_id,
                )

                for _, chunk_id, probabilities

                in candidates
            )

            contradictions = []

            for (
                premise,
                chunk_id,
                probabilities,
            ) in candidates:

                confidence = probabilities[
                    self.CONTRADICTION_INDEX
                ]

                if confidence < self.minimum_confidence:
                    continue

                # Screen predictions involving clearly
                # different named subjects.
                if different_explicit_subjects(
                    premise,
                    claim,
                ):

                    self.last_filtered_contradictions += 1

                    continue

                contradictions.append(
                    (
                        confidence,
                        chunk_id,
                    )
                )

            # Preserve contradiction priority.
            if contradictions:

                _, evidence_chunk_id = max(
                    contradictions
                )

                status = "contradicted"

            elif support_score >= self.minimum_confidence:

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
