
"""Bounded, evidence-grounded two-hop reasoning."""

import math
import re

from dataclasses import dataclass
from typing import List, Optional, Sequence

from .generation import AnswerGenerator
from .models import GeneratedAnswer, SearchResult
from .query_analysis import QueryAnalyzer
from .verification import extract_claims


NAME = r"[A-Za-z][A-Za-z '\-]{0,79}?"

LOCATION_FACT = re.compile(
    rf"(?P<subject>{NAME}) is located in "
    rf"the country of (?P<country>{NAME})\.",
    re.IGNORECASE,
)

CAPITAL_FACT = re.compile(
    rf"the capital of (?P<country>{NAME}) "
    rf"is (?P<capital>{NAME})\.",
    re.IGNORECASE,
)


def normalize_entity(text: str) -> str:

    return " ".join(
        text.casefold().split()
    )


@dataclass(frozen=True)
class RelationFact:
    subject: str
    object: str
    claim: str
    citation_id: str
    retrieval_score: float


@dataclass(frozen=True)
class BridgeProof:
    subject: str
    intermediate: str
    conclusion: str
    first_claim: str
    first_citation: str
    second_claim: str
    second_citation: str

    def to_answer(self) -> GeneratedAnswer:

        return GeneratedAnswer(
            text=(
                f"{self.first_claim} "
                f"{self.second_claim}"
            ),
            citations=list(dict.fromkeys([
                self.first_citation,
                self.second_citation,
            ])),
            claim_citations=[
                [self.first_citation],
                [self.second_citation],
            ],
        )


class BridgeReasoner:
    """Connect explicit location and capital relations."""

    def __init__(
        self,
        minimum_retrieval_score: float = 0.08,
    ) -> None:

        if not 0 <= minimum_retrieval_score <= 1:
            raise ValueError("Invalid retrieval threshold")

        self.minimum_retrieval_score = (
            minimum_retrieval_score
        )

    def _locations(
        self,
        subject: str,
        evidence: Sequence[SearchResult],
    ) -> List[RelationFact]:

        facts = []

        for item in evidence:

            for claim in extract_claims(
                item.chunk.text
            ):

                match = LOCATION_FACT.fullmatch(claim)

                if match is None:
                    continue

                if normalize_entity(
                    match.group("subject")
                ) != normalize_entity(subject):
                    continue

                facts.append(
                    RelationFact(
                        subject=match.group("subject"),
                        object=match.group("country"),
                        claim=claim,
                        citation_id=item.chunk.chunk_id,
                        retrieval_score=item.score,
                    )
                )

        return facts

    def _capitals(
        self,
        country: str,
        evidence: Sequence[SearchResult],
    ) -> List[RelationFact]:

        facts = []

        for item in evidence:

            for claim in extract_claims(
                item.chunk.text
            ):

                match = CAPITAL_FACT.fullmatch(claim)

                if match is None:
                    continue

                if normalize_entity(
                    match.group("country")
                ) != normalize_entity(country):
                    continue

                facts.append(
                    RelationFact(
                        subject=match.group("country"),
                        object=match.group("capital"),
                        claim=claim,
                        citation_id=item.chunk.chunk_id,
                        retrieval_score=item.score,
                    )
                )

        return facts

    def _unique_fact(
        self,
        facts: Sequence[RelationFact],
    ) -> Optional[RelationFact]:

        if not facts:
            return None

        # Multiple distinct entities indicate ambiguity.
        objects = {
            normalize_entity(fact.object)
            for fact in facts
        }

        if len(objects) != 1:
            return None

        eligible = [
            fact
            for fact in facts
            if math.isfinite(fact.retrieval_score)
            and self.minimum_retrieval_score
            <= fact.retrieval_score
            <= 1.0
        ]

        if not eligible:
            return None

        return max(
            eligible,
            key=lambda fact: (
                fact.retrieval_score,
                fact.citation_id,
            ),
        )

    def intermediate(
        self,
        subject: str,
        evidence: Sequence[SearchResult],
    ) -> Optional[str]:

        fact = self._unique_fact(
            self._locations(
                subject,
                evidence,
            )
        )

        return fact.object if fact else None

    def resolve(
        self,
        subject: str,
        evidence: Sequence[SearchResult],
    ) -> Optional[BridgeProof]:

        first = self._unique_fact(
            self._locations(
                subject,
                evidence,
            )
        )

        if first is None:
            return None

        second = self._unique_fact(
            self._capitals(
                first.object,
                evidence,
            )
        )

        if second is None:
            return None

        return BridgeProof(
            subject=first.subject,
            intermediate=first.object,
            conclusion=second.object,
            first_claim=first.claim,
            first_citation=first.citation_id,
            second_claim=second.claim,
            second_citation=second.citation_id,
        )


class BridgeAnswerGenerator(AnswerGenerator):
    """Use a verified evidence-chain candidate when applicable."""

    def __init__(
        self,
        generator: AnswerGenerator,
        analyzer: QueryAnalyzer,
        reasoner: BridgeReasoner,
    ) -> None:

        self.generator = generator
        self.analyzer = analyzer
        self.reasoner = reasoner

    def generate(
        self,
        question: str,
        evidence: Sequence[SearchResult],
    ) -> GeneratedAnswer:

        analysis = self.analyzer.analyze(question)

        if not analysis.requires_multi_hop:

            return self.generator.generate(
                question,
                evidence,
            )

        proof = self.reasoner.resolve(
            analysis.bridge_subject,
            evidence,
        )

        # Never fall back to an unsupported answer
        # when the required evidence chain is incomplete.
        if proof is None:
            return GeneratedAnswer("", [], [])

        return proof.to_answer()
