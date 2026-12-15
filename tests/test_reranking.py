
"""Regression tests for cross-encoder reranking."""

from unittest.mock import Mock

import pytest

from fairtrust_rag.config import Settings
from fairtrust_rag.models import Chunk, SearchResult
from fairtrust_rag.pipeline import FairTrustRAG
from fairtrust_rag.reranking import CrossEncoderReranker


def create_evidence(
    chunk_id,
    text,
    score=0.85,
):

    return SearchResult(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id=f"doc_{chunk_id}",
            text=text,
            source=f"{chunk_id}.txt",
        ),
        score=score,
        bm25_score=1.5,
        rrf_score=0.032,
    )


def create_reranker(
    scores,
    minimum_score=None,
):

    model = Mock()
    model.predict.return_value = scores

    return CrossEncoderReranker(
        cross_encoder=model,
        minimum_score=minimum_score,
    )


def test_neural_ranking_changes_order():

    evidence = [
        create_evidence(
            "a",
            "Water freezes at zero degrees Celsius.",
            0.90,
        ),
        create_evidence(
            "b",
            "Python is a programming language.",
            0.80,
        ),
    ]

    reranker = create_reranker([-3.0, 8.0])

    results = reranker.rerank(
        "What is Python?",
        evidence,
    )

    assert results[0].chunk.chunk_id == "b"
    assert results[0].reranker_score == 8.0
    assert results[1].reranker_score == -3.0


def test_original_scores_are_preserved():

    original = create_evidence(
        "a",
        "Python is a programming language.",
    )

    reranker = create_reranker([7.5])

    result = reranker.rerank(
        "What is Python?",
        [original],
    )[0]

    assert result.score == original.score
    assert result.bm25_score == original.bm25_score
    assert result.rrf_score == original.rrf_score
    assert result.reranker_score == 7.5
    assert original.reranker_score is None


def test_top_k_limit():

    evidence = [
        create_evidence("a", "Python programming."),
        create_evidence("b", "Python automation."),
        create_evidence("c", "Python data science."),
    ]

    reranker = create_reranker([1.0, 3.0, 2.0])

    results = reranker.rerank(
        "Python",
        evidence,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "b"


def test_optional_relevance_filter():

    evidence = [
        create_evidence("a", "Python programming."),
        create_evidence("b", "The ocean contains salt."),
    ]

    reranker = create_reranker(
        [6.0, -5.0],
        minimum_score=0.0,
    )

    results = reranker.rerank(
        "Python",
        evidence,
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "a"


def test_empty_evidence():

    reranker = create_reranker([])

    assert reranker.rerank(
        "Python",
        [],
    ) == []

    reranker.model.predict.assert_not_called()


def test_empty_question():

    reranker = create_reranker([1.0])

    assert reranker.rerank(
        " ",
        [create_evidence("a", "Python programming.")],
    ) == []

    reranker.model.predict.assert_not_called()


def test_empty_passages_are_skipped():

    reranker = create_reranker([2.0])

    results = reranker.rerank(
        "Python",
        [
            create_evidence("a", " "),
            create_evidence("b", "Python programming."),
        ],
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "b"


def test_deterministic_tie_breaking():

    evidence = [
        create_evidence("b", "Python programming."),
        create_evidence("a", "Python automation."),
    ]

    reranker = create_reranker([5.0, 5.0])

    results = reranker.rerank(
        "Python",
        evidence,
    )

    assert results[0].chunk.chunk_id == "a"


@pytest.mark.parametrize(
    "scores",
    [
        [float("nan")],
        [float("inf")],
        [[1.0, 2.0]],
        ["invalid"],
    ],
)
def test_invalid_scores_are_rejected(scores):

    reranker = create_reranker(scores)

    with pytest.raises(ValueError):
        reranker.rerank(
            "Python",
            [create_evidence("a", "Python programming.")],
        )


def test_prediction_count_mismatch():

    reranker = create_reranker([])

    with pytest.raises(ValueError):
        reranker.rerank(
            "Python",
            [create_evidence("a", "Python programming.")],
        )


def test_single_value_prediction_rows():

    reranker = create_reranker([[4.5]])

    results = reranker.rerank(
        "Python",
        [create_evidence("a", "Python programming.")],
    )

    assert results[0].reranker_score == 4.5


def test_reranking_disabled_by_default():

    pipeline = FairTrustRAG(Settings())

    assert pipeline.reranker is None


def test_pipeline_reranking_integration():

    settings = Settings(
        embedding_provider="hashing",
        verification_provider="lexical",
        minimum_claim_support=1.0,
        reranking_enabled=True,
        reranker_candidate_k=10,
        minimum_retrieval_score=0.50,
        top_k=1,
    )

    reranker = create_reranker([-4.0, 8.0])

    pipeline = FairTrustRAG(
        settings=settings,
        reranker=reranker,
    )

    pipeline.retriever.search = Mock(
        return_value=[
            create_evidence(
                "science",
                "Water freezes at zero degrees Celsius.",
                0.90,
            ),
            create_evidence(
                "python",
                "Python is a programming language.",
                0.80,
            ),
        ]
    )

    report = pipeline.ask(
        "What is Python?"
    )

    assert report.decision == "answer"
    assert report.citations == ["python"]

    assert len(report.retrieved) == 1

    assert report.retrieved[0].reranker_score == 8.0

    assert report.to_dict()["retrieved"][0][
        "reranker_score"
    ] == 8.0

    pipeline.retriever.search.assert_called_once_with(
        "What is Python?",
        10,
    )


def test_high_neural_score_cannot_override_safety():

    settings = Settings(
        reranking_enabled=True,
        minimum_retrieval_score=0.50,
        retrieval_retry_enabled=False,
    )

    reranker = create_reranker([10.0])

    pipeline = FairTrustRAG(
        settings=settings,
        reranker=reranker,
    )

    pipeline.retriever.search = Mock(
        return_value=[
            create_evidence(
                "a",
                "Python is a programming language.",
                0.05,
            )
        ]
    )

    pipeline.generator.generate = Mock()

    report = pipeline.ask(
        "What is Python?"
    )

    assert report.decision == "abstain"
    assert report.risk_score == 1.0

    pipeline.generator.generate.assert_not_called()


def test_reranking_after_retry():

    settings = Settings(
        reranking_enabled=True,
        reranker_candidate_k=20,
        minimum_retrieval_score=0.50,
        retrieval_retry_enabled=True,
        minimum_claim_support=1.0,
    )

    reranker = create_reranker([5.0])

    pipeline = FairTrustRAG(
        settings=settings,
        reranker=reranker,
    )

    pipeline.retriever.search = Mock(
        return_value=[
            create_evidence(
                "a",
                "Unrelated passage.",
                0.10,
            )
        ]
    )

    pipeline.retriever.search_many = Mock(
        return_value=[
            create_evidence(
                "b",
                "Python is a programming language.",
                0.95,
            )
        ]
    )

    report = pipeline.ask(
        "What is Python?"
    )

    assert report.decision == "answer"
    assert report.retrieval_attempts == 2
    assert report.citations == ["b"]

    assert reranker.model.predict.call_count == 2

    retry_pairs = (
        reranker.model.predict.call_args.args[0]
    )

    assert retry_pairs[0][0] == "What is Python?"

    pipeline.retriever.search_many.assert_called_once()


def test_filtering_all_candidates_causes_abstention():

    settings = Settings(
        reranking_enabled=True,
        retrieval_retry_enabled=False,
    )

    reranker = create_reranker(
        [-5.0],
        minimum_score=0.0,
    )

    pipeline = FairTrustRAG(
        settings=settings,
        reranker=reranker,
    )

    pipeline.retriever.search = Mock(
        return_value=[
            create_evidence(
                "a",
                "Unrelated passage.",
                0.90,
            )
        ]
    )

    report = pipeline.ask(
        "What is Python?"
    )

    assert report.decision == "abstain"
    assert report.retrieved == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reranker_candidate_k": 0},
        {"reranker_batch_size": 0},
        {"minimum_reranker_score": float("nan")},
        {"reranker_model": ""},
        {
            "reranking_enabled": True,
            "reranker_candidate_k": 1,
        },
    ],
)
def test_invalid_reranking_configuration(kwargs):

    with pytest.raises(ValueError):
        Settings(**kwargs)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5],
)
def test_invalid_top_k(top_k):

    reranker = create_reranker([1.0])

    with pytest.raises(ValueError):
        reranker.rerank(
            "Python",
            [create_evidence("a", "Python programming.")],
            top_k=top_k,
        )
