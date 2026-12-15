
import pytest

from fairtrust_rag.models import (
    Chunk,
    SearchResult,
    GeneratedAnswer,
    ClaimVerification,
)

from fairtrust_rag.trust import calculate_risk, decide


WEIGHTS = {
    "retrieval": 0.35,
    "unsupported_claims": 0.55,
    "citation": 0.10,
}


@pytest.fixture
def evidence():
    return [
        SearchResult(
            Chunk(
                "chunk_1",
                "doc_1",
                "Python is a programming language.",
                "python.txt",
            ),
            0.95,
        )
    ]


@pytest.fixture
def supported_claim():
    return ClaimVerification(
        claim="Python is a programming language.",
        status="supported",
        support_score=0.95,
        evidence_chunk_id="chunk_1",
    )


@pytest.mark.parametrize(
    "status",
    ["insufficient_evidence", "contradicted"],
)
def test_unsupported_claim_is_rejected(evidence, status):

    claims = [
        ClaimVerification(
            claim="Python is a planet.",
            status=status,
            support_score=0.1,
            evidence_chunk_id="chunk_1",
        )
    ]

    answer = GeneratedAnswer(
        text="Python is a planet.",
        citations=["chunk_1"],
    )

    risk = calculate_risk(
        evidence, claims, answer, 0.10, WEIGHTS
    )

    decision, _ = decide(risk, 0.55)

    assert risk == 1.0
    assert decision == "abstain"


def test_empty_claims_are_rejected(evidence):

    answer = GeneratedAnswer(
        text="An unverified answer.",
        citations=[],
    )

    risk = calculate_risk(
        evidence, [], answer, 0.10, WEIGHTS
    )

    assert risk == 1.0


def test_empty_answer_is_rejected(evidence, supported_claim):

    answer = GeneratedAnswer(
        text="",
        citations=[],
    )

    risk = calculate_risk(
        evidence,
        [supported_claim],
        answer,
        0.10,
        WEIGHTS,
    )

    assert risk == 1.0


def test_supported_answer_is_accepted(evidence, supported_claim):

    answer = GeneratedAnswer(
        text="Python is a programming language.",
        citations=["chunk_1"],
    )

    risk = calculate_risk(
        evidence,
        [supported_claim],
        answer,
        0.10,
        WEIGHTS,
    )

    decision, _ = decide(risk, 0.55)

    assert risk == 0.0
    assert decision == "answer"


def test_maximum_risk_cannot_be_accepted():

    decision, _ = decide(
        risk=1.0,
        maximum_answer_risk=1.0,
    )

    assert decision == "abstain"


def test_invalid_evidence_reference_is_rejected(evidence):

    claims = [
        ClaimVerification(
            claim="Python is a programming language.",
            status="supported",
            support_score=0.95,
            evidence_chunk_id="nonexistent_chunk",
        )
    ]

    answer = GeneratedAnswer(
        text="Python is a programming language.",
        citations=["nonexistent_chunk"],
    )

    risk = calculate_risk(
        evidence, claims, answer, 0.10, WEIGHTS
    )

    assert risk == 1.0


def test_missing_citations_increase_risk(evidence, supported_claim):

    answer = GeneratedAnswer(
        text="Python is a programming language.",
        citations=[],
    )

    risk = calculate_risk(
        evidence,
        [supported_claim],
        answer,
        0.10,
        WEIGHTS,
    )

    assert risk == pytest.approx(0.10)


def test_invalid_risk_is_rejected():

    decision, _ = decide(
        risk=float("nan"),
        maximum_answer_risk=0.55,
    )

    assert decision == "abstain"
