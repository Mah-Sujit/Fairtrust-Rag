
"""Regression tests for research evaluation."""

from unittest.mock import Mock

import pytest

from fairtrust_rag.deduplication import (
    DeduplicatingAnswerGenerator,
    SemanticDeduplicator,
    cosine_similarity,
)
from fairtrust_rag.evaluation import (
    exact_match,
    token_f1,
    load_cases,
    retrieval_metrics,
    summarize_results,
)
from fairtrust_rag.models import (
    Chunk,
    ClaimVerification,
    GeneratedAnswer,
    SearchResult,
)


class ConstantEmbedder:

    def embed_many(self, texts):
        return [
            [1.0, 0.0]
            for _ in texts
        ]


def create_deduplicator():

    verifier = Mock()

    verifier.verify.side_effect = (
        lambda claims, evidence: [
            ClaimVerification(
                claim=claims[0],
                status="supported",
                support_score=0.99,
                evidence_chunk_id="dedup_evidence",
            )
        ]
    )

    return SemanticDeduplicator(
        embedder=ConstantEmbedder(),
        verifier=verifier,
    )


def make_answer(first, second):

    return GeneratedAnswer(
        text=f"{first} {second}",
        citations=["a", "b"],
        claim_citations=[
            ["a"],
            ["b"],
        ],
    )


def test_cosine_similarity():

    assert cosine_similarity(
        [1.0, 0.0],
        [1.0, 0.0],
    ) == pytest.approx(1.0)

    assert cosine_similarity(
        [1.0, 0.0],
        [0.0, 1.0],
    ) == pytest.approx(0.0)


def test_semantic_duplicates_removed():

    answer = make_answer(
        "Python is a programming language.",
        "Python is a language for programming.",
    )

    result = create_deduplicator().deduplicate(
        answer
    )

    assert result.text == (
        "Python is a programming language."
    )

    assert result.citations == ["a"]

    assert result.claim_citations == [
        ["a"]
    ]


@pytest.mark.parametrize(
    "first,second",
    [
        (
            "The system works.",
            "The system does not work.",
        ),
        (
            "The model contains 10 layers.",
            "The model contains 20 layers.",
        ),
        (
            "The intervention may work.",
            "The intervention will work.",
        ),
    ],
)
def test_distinct_claims_are_preserved(
    first,
    second,
):

    answer = make_answer(
        first,
        second,
    )

    result = create_deduplicator().deduplicate(
        answer
    )

    assert result == answer


def test_mutual_entailment_required():

    deduplicator = create_deduplicator()

    answer = make_answer(
        "Python is a programming language.",
        "Python is an interpreted programming language.",
    )

    deduplicator.verifier.verify.side_effect = [
        [
            ClaimVerification(
                "Python is an interpreted programming language.",
                "supported",
                0.99,
                "dedup_evidence",
            )
        ],
        [
            ClaimVerification(
                "Python is a programming language.",
                "insufficient_evidence",
                0.30,
            )
        ],
    ]

    assert (
        deduplicator.deduplicate(answer)
        == answer
    )


def test_malformed_citation_mapping_preserved():

    answer = GeneratedAnswer(
        text="Python is useful. Python is helpful.",
        citations=["a", "b"],
        claim_citations=[["a"]],
    )

    result = create_deduplicator().deduplicate(
        answer
    )

    assert result == answer


def test_unknown_citations_not_hidden():

    answer = make_answer(
        "Python is useful.",
        "Python is helpful.",
    )

    generator = Mock()
    generator.generate.return_value = answer

    deduplicator = Mock()

    wrapped = DeduplicatingAnswerGenerator(
        generator,
        deduplicator,
    )

    evidence = [
        SearchResult(
            Chunk(
                "a",
                "doc",
                "Python is useful.",
                "facts.txt",
            ),
            0.95,
        )
    ]

    assert wrapped.generate(
        "What is Python?",
        evidence,
    ) == answer

    deduplicator.deduplicate.assert_not_called()


def test_answer_metrics():

    assert exact_match(
        "The Paris.",
        "Paris",
    ) == 1.0

    assert token_f1(
        "Paris is in France",
        "Paris",
    ) == pytest.approx(0.40)

    assert token_f1(
        None,
        "Paris",
    ) == 0.0

    assert exact_match(
        "Paris",
        None,
    ) is None


def test_retrieval_metrics():

    evidence = [
        SearchResult(
            Chunk(
                "a",
                "d1",
                "Distractor.",
                "documents/other.txt",
            ),
            0.95,
        ),
        SearchResult(
            Chunk(
                "b",
                "d2",
                "Relevant evidence.",
                "documents/gold.txt",
            ),
            0.90,
        ),
    ]

    metrics = retrieval_metrics(
        evidence,
        [
            "benchmark/gold.txt",
            "benchmark/missing.txt",
        ],
    )

    assert metrics[
        "supporting_document_recall"
    ] == 0.5

    assert metrics[
        "retrieval_reciprocal_rank"
    ] == 0.5


def test_selective_error_rate():

    results = [
        {
            "decision": "answer",
            "answer_correct": True,
            "decision_correct": True,
            "risk_score": 0.10,
        },
        {
            "decision": "answer",
            "answer_correct": False,
            "decision_correct": False,
            "risk_score": 0.20,
        },
        {
            "decision": "abstain",
            "answer_correct": False,
            "decision_correct": True,
            "risk_score": 1.0,
        },
    ]

    summary = summarize_results(results)

    assert summary["coverage"] == pytest.approx(
        2 / 3
    )

    assert summary[
        "selective_error_rate"
    ] == 0.50


def test_duplicate_evaluation_ids_rejected(
    tmp_path,
):

    path = tmp_path / "cases.jsonl"

    case = (
        '{"case_id":"q1","question":"What is AI?"}\n'
    )

    path.write_text(
        case + case,
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_cases(path)
