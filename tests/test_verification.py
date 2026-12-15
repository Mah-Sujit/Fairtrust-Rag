
import pytest

from fairtrust_rag.models import Chunk, SearchResult
from fairtrust_rag.verification import NLIEvidenceVerifier


class FakeCrossEncoder:
    """Deterministic NLI model for regression testing."""

    def __init__(self, outputs):
        self.outputs = outputs

    def predict(self, pairs):
        assert len(pairs) == len(self.outputs)
        return self.outputs


@pytest.fixture
def evidence():
    return [
        SearchResult(
            Chunk(
                "chunk_1",
                "doc_1",
                "Python is a programming language.",
                "support.txt",
            ),
            0.95,
        ),
        SearchResult(
            Chunk(
                "chunk_2",
                "doc_2",
                "Python is not a programming language.",
                "contradiction.txt",
            ),
            0.90,
        ),
    ]


def test_conflicting_evidence_is_not_accepted(evidence):

    model = FakeCrossEncoder([
        [0.1, 5.0, 0.1],
        [5.0, 0.1, 0.1],
    ])

    verifier = NLIEvidenceVerifier(
        cross_encoder=model,
        minimum_confidence=0.50,
    )

    results = verifier.verify(
        ["Python is a programming language."],
        evidence,
    )

    assert results[0].status == "contradicted"
    assert results[0].evidence_chunk_id == "chunk_2"


def test_conflict_detection_is_order_independent(evidence):

    model = FakeCrossEncoder([
        [5.0, 0.1, 0.1],
        [0.1, 5.0, 0.1],
    ])

    verifier = NLIEvidenceVerifier(
        cross_encoder=model,
        minimum_confidence=0.50,
    )

    results = verifier.verify(
        ["Python is a programming language."],
        list(reversed(evidence)),
    )

    assert results[0].status == "contradicted"
    assert results[0].evidence_chunk_id == "chunk_2"


def test_support_without_contradiction(evidence):

    model = FakeCrossEncoder([
        [0.1, 5.0, 0.1],
    ])

    verifier = NLIEvidenceVerifier(
        cross_encoder=model,
        minimum_confidence=0.50,
    )

    results = verifier.verify(
        ["Python is a programming language."],
        evidence[:1],
    )

    assert results[0].status == "supported"
    assert results[0].evidence_chunk_id == "chunk_1"


def test_neutral_evidence_is_insufficient(evidence):

    model = FakeCrossEncoder([
        [0.1, 0.1, 5.0],
    ])

    verifier = NLIEvidenceVerifier(
        cross_encoder=model,
        minimum_confidence=0.50,
    )

    results = verifier.verify(
        ["Python was invented in 1800."],
        evidence[:1],
    )

    assert results[0].status == "insufficient_evidence"
    assert results[0].evidence_chunk_id is None


def test_missing_evidence_is_insufficient():

    verifier = NLIEvidenceVerifier(
        cross_encoder=FakeCrossEncoder([]),
        minimum_confidence=0.50,
    )

    results = verifier.verify(
        ["Python is a programming language."],
        [],
    )

    assert results[0].status == "insufficient_evidence"


def test_empty_evidence_text_is_handled():

    evidence = [
        SearchResult(
            Chunk(
                "empty_chunk",
                "empty_doc",
                "   ",
                "empty.txt",
            ),
            0.90,
        )
    ]

    verifier = NLIEvidenceVerifier(
        cross_encoder=FakeCrossEncoder([]),
    )

    results = verifier.verify(
        ["Python is a programming language."],
        evidence,
    )

    assert results[0].status == "insufficient_evidence"
    assert results[0].support_score == 0.0
    assert results[0].evidence_chunk_id is None