
import pytest

from fairtrust_rag.config import Settings
from fairtrust_rag.generation import AnswerGenerator
from fairtrust_rag.models import Chunk, GeneratedAnswer
from fairtrust_rag.pipeline import FairTrustRAG


class FixedAnswerGenerator(AnswerGenerator):
    """Deterministic generator for testing citations."""

    def __init__(self, text, citations):
        self.text = text
        self.citations = citations

    def generate(self, question, evidence):
        return GeneratedAnswer(
            text=self.text,
            citations=self.citations,
        )


def create_pipeline(text, citations):

    settings = Settings(
        embedding_provider="hashing",
        verification_provider="lexical",
        minimum_claim_support=1.0,
        minimum_retrieval_score=0.01,
        citation_verification_enabled=True,
        conflict_detection_enabled=False,
    )

    pipeline = FairTrustRAG(
        settings=settings,
        generator=FixedAnswerGenerator(
            text,
            citations,
        ),
    )

    pipeline.store.add([
        Chunk(
            "valid_chunk",
            "doc_1",
            "Python is a programming language.",
            "python.txt",
        ),
        Chunk(
            "other_chunk",
            "doc_2",
            "Water freezes at zero degrees Celsius.",
            "science.txt",
        ),
    ])

    return pipeline


@pytest.mark.parametrize(
    "citations",
    [
        [],
        ["unknown_chunk"],
        ["other_chunk"],
        ["valid_chunk", "unknown_chunk"],
    ],
)
def test_invalid_citations_trigger_abstention(citations):

    pipeline = create_pipeline(
        "Python is a programming language.",
        citations,
    )

    report = pipeline.ask(
        "Python is a programming language."
    )

    assert report.decision == "abstain"
    assert report.risk_score == 1.0
    assert report.answer is None
    assert report.citations == []
    assert "citation verification" in report.reason


def test_valid_citations_allow_answer():

    pipeline = create_pipeline(
        "Python is a programming language.",
        ["valid_chunk"],
    )

    report = pipeline.ask(
        "Python is a programming language."
    )

    assert report.decision == "answer"
    assert report.citation_coverage == 1.0
    assert report.citation_precision == 1.0


def test_partial_citation_coverage_is_rejected():

    pipeline = create_pipeline(
        "Python is a programming language. "
        "Water freezes at zero degrees Celsius.",
        ["valid_chunk"],
    )

    report = pipeline.ask(
        "Python is a programming language."
    )

    assert report.citation_coverage == 0.5
    assert report.decision == "abstain"
    assert report.risk_score == 1.0
    assert report.answer is None
