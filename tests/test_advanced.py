
"""Regression tests for advanced FairTrust-RAG."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from fairtrust_rag.advanced_pipeline import AdvancedFairTrustRAG
from fairtrust_rag.claims import AtomicClaimDecomposer
from fairtrust_rag.config import Settings
from fairtrust_rag.models import (
    Chunk,
    ClaimVerification,
    GeneratedAnswer,
    SearchResult,
)
from fairtrust_rag.query_analysis import QueryAnalyzer
from fairtrust_rag.reasoning import BridgeReasoner
from fairtrust_rag.uncertainty import UncertaintyEstimator


BRIDGE_QUESTION = (
    "What is the capital of the country "
    "where Lyon is located?"
)


def make_evidence(
    identifier,
    text,
    score=0.95,
):

    return SearchResult(
        chunk=Chunk(
            identifier,
            f"doc_{identifier}",
            text,
            f"{identifier}.txt",
        ),
        score=score,
    )


def supported_verifier():

    verifier = Mock()

    verifier.verify.side_effect = (
        lambda claims, evidence: [
            ClaimVerification(
                claim=claim,
                status="supported",
                support_score=0.99,
                evidence_chunk_id=evidence[0].chunk.chunk_id,
            )
            for claim in claims
        ]
    )

    return verifier


# Phase 3.8: Query analysis.


@pytest.mark.parametrize(
    "question,intent",
    [
        ("What is Python?", "definition"),
        ("When was Python created?", "temporal"),
        ("Where is Paris?", "location"),
        ("Who created Python?", "person"),
        ("Compare Python and Java", "comparison"),
        ("Why does this work?", "explanation"),
        ("Is Python interpreted?", "yes_no"),
    ],
)
def test_query_classification(question, intent):

    result = QueryAnalyzer().analyze(question)

    assert result.intent == intent


def test_bridge_query_analysis():

    result = QueryAnalyzer().analyze(
        BRIDGE_QUESTION
    )

    assert result.requires_multi_hop
    assert result.bridge_subject == "Lyon"

    assert result.first_hop_query == (
        "Which country is Lyon located in?"
    )


def test_empty_query_rejected():

    with pytest.raises(ValueError):
        QueryAnalyzer().analyze(" ")


# Phase 3.6: Atomic claim decomposition.


def test_atomic_claim_decomposition():

    decomposer = AtomicClaimDecomposer(
        supported_verifier()
    )

    result = decomposer.split_claim(
        "Python is a programming language and "
        "Java is an object-oriented language."
    )

    assert result == [
        "Python is a programming language.",
        "Java is an object-oriented language.",
    ]


@pytest.mark.parametrize(
    "claim",
    [
        "Python is not outdated and Java is useful.",
        "Python may be useful and Java is popular.",
        "If Python is installed and Java is available.",
        "Python is fast and efficient.",
    ],
)
def test_ambiguous_claims_preserved(claim):

    decomposer = AtomicClaimDecomposer(
        supported_verifier()
    )

    assert decomposer.split_claim(claim) == [
        claim
    ]


def test_atomic_citation_attribution():

    original = (
        "Python is a programming language and "
        "Java is an object-oriented language."
    )

    answer = GeneratedAnswer(
        text=original,
        citations=["a"],
        claim_citations=[["a"]],
    )

    decomposer = AtomicClaimDecomposer(
        supported_verifier()
    )

    result = decomposer.decompose(
        answer,
        [make_evidence("a", original)],
    )

    assert result.claim_citations == [
        ["a"],
        ["a"],
    ]

    assert result.citations == ["a"]


def test_unsupported_original_is_not_rewritten():

    original = (
        "Python is a programming language and "
        "Java is an object-oriented language."
    )

    verifier = Mock()

    def verify(claims, evidence):

        if (
            claims[0] == original
            and evidence[0].chunk.chunk_id == "a"
        ):

            return [
                ClaimVerification(
                    claims[0],
                    "insufficient_evidence",
                    0.20,
                )
            ]

        return [
            ClaimVerification(
                claims[0],
                "supported",
                0.99,
                evidence[0].chunk.chunk_id,
            )
        ]

    verifier.verify.side_effect = verify

    answer = GeneratedAnswer(
        text=original,
        citations=["a"],
        claim_citations=[["a"]],
    )

    decomposer = AtomicClaimDecomposer(
        verifier
    )

    assert decomposer.decompose(
        answer,
        [make_evidence("a", original)],
    ) == answer


def test_unknown_atomic_citation_preserved():

    answer = GeneratedAnswer(
        text=(
            "Python is a programming language and "
            "Java is useful."
        ),
        citations=["unknown"],
        claim_citations=[["unknown"]],
    )

    decomposer = AtomicClaimDecomposer(
        supported_verifier()
    )

    assert decomposer.decompose(
        answer,
        [],
    ) == answer


# Phase 3.7: Multi-hop reasoning.


def bridge_evidence():

    return [
        make_evidence(
            "location",
            "Lyon is located in the country of France.",
        ),
        make_evidence(
            "capital",
            "The capital of France is Paris.",
        ),
    ]


def test_complete_bridge_proof():

    proof = BridgeReasoner().resolve(
        "Lyon",
        bridge_evidence(),
    )

    assert proof is not None
    assert proof.intermediate == "France"
    assert proof.conclusion == "Paris"

    answer = proof.to_answer()

    assert answer.citations == [
        "location",
        "capital",
    ]

    assert answer.claim_citations == [
        ["location"],
        ["capital"],
    ]


def test_missing_second_hop():

    proof = BridgeReasoner().resolve(
        "Lyon",
        bridge_evidence()[:1],
    )

    assert proof is None


def test_missing_first_hop():

    proof = BridgeReasoner().resolve(
        "Lyon",
        bridge_evidence()[1:],
    )

    assert proof is None


def test_unrelated_capital_rejected():

    evidence = [
        bridge_evidence()[0],
        make_evidence(
            "other",
            "The capital of Germany is Berlin.",
        ),
    ]

    assert BridgeReasoner().resolve(
        "Lyon",
        evidence,
    ) is None


def test_ambiguous_capitals_rejected():

    evidence = bridge_evidence() + [
        make_evidence(
            "conflict",
            "The capital of France is Marseille.",
        )
    ]

    assert BridgeReasoner().resolve(
        "Lyon",
        evidence,
    ) is None


def test_ambiguous_intermediate_rejected():

    evidence = bridge_evidence() + [
        make_evidence(
            "conflict",
            "Lyon is located in the country of Germany.",
        )
    ]

    assert BridgeReasoner().resolve(
        "Lyon",
        evidence,
    ) is None


def test_low_relevance_hop_rejected():

    evidence = bridge_evidence()

    evidence[1] = replace(
        evidence[1],
        score=0.01,
    )

    assert BridgeReasoner(
        minimum_retrieval_score=0.50
    ).resolve(
        "Lyon",
        evidence,
    ) is None


# Advanced pipeline integration.


def create_pipeline():

    return AdvancedFairTrustRAG(
        Settings(
            embedding_provider="hashing",
            verification_provider="lexical",
            minimum_claim_support=1.0,
            minimum_retrieval_score=0.50,
            top_k=1,
            retrieval_retry_enabled=False,
            conflict_detection_enabled=False,
            citation_verification_enabled=True,
        )
    )


def test_two_hop_pipeline():

    pipeline = create_pipeline()

    first, second = bridge_evidence()

    pipeline.retriever.search = Mock(
        side_effect=[
            [first],
            [second],
        ]
    )

    report = pipeline.ask(BRIDGE_QUESTION)

    assert report.decision == "answer"

    assert report.bridge_candidate is not None

    assert report.bridge_candidate.conclusion == (
        "Paris"
    )

    assert report.citation_precision == 1.0
    assert report.citation_coverage == 1.0

    assert report.citations == [
        "location",
        "capital",
    ]

    assert len(report.retrieval_trace) == 2

    assert report.retrieval_trace[0]["query"] == (
        "Which country is Lyon located in?"
    )

    assert report.retrieval_trace[1]["query"] == (
        "What is the capital of France?"
    )


def test_incomplete_chain_abstains():

    pipeline = create_pipeline()

    first = bridge_evidence()[0]

    pipeline.retriever.search = Mock(
        side_effect=[
            [first],
            [],
        ]
    )

    report = pipeline.ask(BRIDGE_QUESTION)

    assert report.decision == "abstain"
    assert report.answer is None
    assert report.bridge_candidate is None


def test_normal_question_uses_standard_retrieval():

    pipeline = create_pipeline()

    pipeline.retriever.search = Mock(
        return_value=[
            make_evidence(
                "python",
                "Python is a programming language.",
            )
        ]
    )

    report = pipeline.ask("What is Python?")

    assert report.decision == "answer"
    assert len(report.retrieval_trace) == 1

    assert report.retrieval_trace[0]["stage"] == (
        "standard"
    )

    assert report.bridge_candidate is None


def test_atomic_disabled_for_lexical_baseline():

    pipeline = create_pipeline()

    assert (
        pipeline.atomic_decomposition_enabled
        is False
    )


# Phase 3.9: Uncertainty estimation.


def test_continuous_uncertainty_features():

    pipeline = create_pipeline()

    pipeline.retriever.search = Mock(
        return_value=[
            make_evidence(
                "python",
                "Python is a programming language.",
                score=0.80,
            )
        ]
    )

    report = pipeline.ask("What is Python?")

    features = report.uncertainty

    assert features.best_semantic_score == 0.80

    assert features.retrieval_uncertainty == (
        pytest.approx(0.20)
    )

    assert features.minimum_claim_support == 1.0

    assert features.calibrated is False


def test_missing_uncertainty_signals():

    pipeline = create_pipeline()

    pipeline.retriever.search = Mock(
        return_value=[]
    )

    report = pipeline.ask("What is Python?")

    features = report.uncertainty

    assert features.best_semantic_score is None
    assert features.best_reranker_logit is None
    assert features.minimum_claim_support is None
    assert features.evidence_count == 0


def test_reranker_uncertainty_features():

    pipeline = create_pipeline()

    pipeline.retriever.search = Mock(
        return_value=[
            make_evidence(
                "python",
                "Python is a programming language.",
            )
        ]
    )

    report = pipeline.ask("What is Python?")

    updated = replace(
        report,
        retrieved=[
            replace(
                report.retrieved[0],
                reranker_score=7.5,
            ),
            replace(
                make_evidence(
                    "other",
                    "Water freezes.",
                    0.50,
                ),
                reranker_score=2.0,
            ),
        ],
    )

    features = UncertaintyEstimator().estimate(
        updated
    )

    assert features.best_reranker_logit == 7.5
    assert features.reranker_logit_margin == 5.5


def test_advanced_report_serialization():

    pipeline = create_pipeline()

    pipeline.retriever.search = Mock(
        return_value=[
            make_evidence(
                "python",
                "Python is a programming language.",
            )
        ]
    )

    result = pipeline.ask(
        "What is Python?"
    ).to_dict()

    assert result["decision"] == "answer"

    assert "query_analysis" in result
    assert "uncertainty" in result
    assert "retrieval_trace" in result

    assert result["uncertainty"]["calibrated"] is False
