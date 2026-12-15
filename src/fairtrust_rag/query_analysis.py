
"""Deterministic query analysis for research experiments."""

import re

from dataclasses import dataclass
from typing import Optional


BRIDGE_PATTERN = re.compile(
    r"what is the capital of the country where "
    r"(?P<subject>[A-Za-z][A-Za-z '\-]{0,79}?) "
    r"is located\??",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryAnalysis:
    question: str
    intent: str
    complexity: str
    requires_multi_hop: bool = False
    bridge_subject: Optional[str] = None
    first_hop_query: Optional[str] = None


class QueryAnalyzer:
    """Identify supported question structures."""

    def analyze(
        self,
        question: str,
    ) -> QueryAnalysis:

        question = " ".join(question.split())

        if not question:
            raise ValueError("question cannot be empty")

        lowered = question.lower()

        bridge = BRIDGE_PATTERN.fullmatch(question)

        if bridge:

            subject = bridge.group("subject").strip()

            return QueryAnalysis(
                question=question,
                intent="bridge_capital",
                complexity="multi_hop",
                requires_multi_hop=True,
                bridge_subject=subject,
                first_hop_query=(
                    f"Which country is {subject} located in?"
                ),
            )

        if re.search(
            r"\b(compare|versus|difference between|"
            r"similarities between|vs)\b",
            lowered,
        ):
            return QueryAnalysis(
                question,
                "comparison",
                "complex",
            )

        if lowered.startswith(("what is ", "define ")):
            return QueryAnalysis(
                question,
                "definition",
                "simple",
            )

        if lowered.startswith(("when ", "what year ")):
            return QueryAnalysis(
                question,
                "temporal",
                "simple",
            )

        if lowered.startswith("where "):
            return QueryAnalysis(
                question,
                "location",
                "simple",
            )

        if lowered.startswith("who "):
            return QueryAnalysis(
                question,
                "person",
                "simple",
            )

        if lowered.startswith(("how ", "why ")):
            return QueryAnalysis(
                question,
                "explanation",
                "complex",
            )

        if lowered.startswith(
            ("is ", "are ", "does ", "do ", "can ")
        ):
            return QueryAnalysis(
                question,
                "yes_no",
                "simple",
            )

        return QueryAnalysis(
            question,
            "general",
            "unknown",
        )
