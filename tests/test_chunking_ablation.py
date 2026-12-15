
"""Regression tests for chunking experiments."""

import pytest

from fairtrust_rag.benchmark_converters import (
    make_context,
)
from fairtrust_rag.chunking_ablation import (
    reset_sentence_corpus,
    summarize_chunking_results,
    compare_chunking_results,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.pipeline import FairTrustRAG


def make_result(
    case_id="case_001",
    decision="abstain",
):

    return {
        "case_id": case_id,
        "question": "Where is Paris?",
        "expected_decision": "answer",
        "reference_answers": ["France"],
        "decision": decision,
        "answer": (
            "France"
            if decision == "answer"
            else None
        ),
        "conflicts": [],
        "conflict_score": 0.0,
        "exact_match": (
            1.0 if decision == "answer" else 0.0
        ),
        "token_f1": (
            1.0 if decision == "answer" else 0.0
        ),
        "supporting_document_recall": 1.0,
        "retrieval_reciprocal_rank": 1.0,
        "all_supporting_documents_found": True,
        "indexed_chunks": 2,
        "indexing_latency_ms": 5.0,
        "inference_latency_ms": 10.0,
    }


def test_sentence_corpus_isolation():

    pipeline = FairTrustRAG(
        Settings(
            embedding_provider="hashing",
            retrieval_mode="semantic",
        )
    )

    first = make_context(
        "France",
        "Paris is the capital of France.",
        "test",
    )

    second = make_context(
        "Germany",
        "Berlin is the capital of Germany.",
        "test",
    )

    reset_sentence_corpus(
        pipeline,
        [first],
    )

    assert len(pipeline.store) == 1

    reset_sentence_corpus(
        pipeline,
        [second],
    )

    assert len(pipeline.store) == 1

    assert all(
        chunk.source == second["source"]
        for chunk in pipeline.store.chunks
    )


def test_sentence_provenance():

    pipeline = FairTrustRAG(Settings())

    context = make_context(
        "France",
        "Paris is the capital of France.",
        "test",
    )

    reset_sentence_corpus(
        pipeline,
        [context],
    )

    chunk = pipeline.store.chunks[0]

    assert chunk.document_id == context["document_id"]

    assert chunk.metadata[
        "chunking_strategy"
    ] == "sentence_aware_v1"


def test_empty_context_rejected():

    pipeline = FairTrustRAG(Settings())

    with pytest.raises(ValueError):

        reset_sentence_corpus(
            pipeline,
            [],
        )


def test_summary_coverage():

    rows = [
        make_result("case_1", "answer"),
        make_result("case_2", "abstain"),
    ]

    summary = summarize_chunking_results(rows)

    assert summary["coverage"] == 0.5

    assert summary["decision_accuracy"] == 0.5


def test_comparison_improvement():

    before = [
        make_result(decision="abstain")
    ]

    after = [
        make_result(decision="answer")
    ]

    comparison = compare_chunking_results(
        before,
        after,
    )

    assert comparison["coverage_change"] == 1.0

    assert (
        comparison["decision_accuracy_change"]
        == 1.0
    )

    assert len(
        comparison["changed_decisions"]
    ) == 1


def test_mismatched_cases_rejected():

    with pytest.raises(ValueError):

        compare_chunking_results(
            [make_result("case_1")],
            [make_result("case_2")],
        )


def test_unanswerable_answer_detected():

    row = make_result(decision="answer")

    row["expected_decision"] = "abstain"

    summary = summarize_chunking_results([row])

    assert summary[
        "answers_on_unanswerable_questions"
    ] == 1

    assert summary[
        "unanswerable_abstention_rate"
    ] == 0.0


def test_empty_results_rejected():

    with pytest.raises(ValueError):

        summarize_chunking_results([])
