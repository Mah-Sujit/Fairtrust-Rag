
"""Controlled comparison of document chunking strategies."""

import time

from collections import Counter

from .benchmark import (
    evidence_metrics,
    reference_metrics,
    reset_corpus,
)
from .hybrid import HybridRetriever
from .models import Document
from .retrieval import InMemoryVectorStore
from .sentence_chunking import (
    chunk_documents_by_sentence,
)


def reset_sentence_corpus(pipeline, contexts):
    """Replace the evidence index using complete sentences."""

    documents = [
        Document(
            document_id=context["document_id"],
            text=(
                context["title"]
                + "\n"
                + context["text"]
            ),
            source=context["source"],
            metadata={
                "title": context["title"],
                "context_fingerprint": (
                    context["context_fingerprint"]
                ),
            },
        )
        for context in contexts
    ]

    chunks = chunk_documents_by_sentence(
        documents,
        pipeline.settings.chunk_size,
        pipeline.settings.chunk_overlap,
    )

    if not chunks:
        raise ValueError(
            "No sentence-aware chunks generated"
        )

    store = InMemoryVectorStore(
        pipeline.store.embedder
    )

    store.add(chunks)

    if pipeline.settings.retrieval_mode == "semantic":

        retriever = store

    else:

        retriever = HybridRetriever(
            vector_store=store,
            mode=pipeline.settings.retrieval_mode,
            candidate_k=(
                pipeline.settings.hybrid_candidate_k
            ),
            rrf_k=pipeline.settings.rrf_k,
        )

    pipeline.store = store
    pipeline.retriever = retriever

    return len(chunks)


def run_chunking_case(pipeline, case, strategy):
    """Evaluate one question under one chunking strategy."""

    if strategy not in ("character", "sentence"):
        raise ValueError(
            f"Unknown chunking strategy: {strategy}"
        )

    indexing_start = time.perf_counter()

    if strategy == "character":

        indexed_chunks = reset_corpus(
            pipeline,
            case["contexts"],
        )

    else:

        indexed_chunks = reset_sentence_corpus(
            pipeline,
            case["contexts"],
        )

    indexing_latency_ms = (
        time.perf_counter() - indexing_start
    ) * 1000

    inference_start = time.perf_counter()

    report = pipeline.ask(
        case["question"]
    ).to_dict()

    inference_latency_ms = (
        time.perf_counter() - inference_start
    ) * 1000

    return {
        "case_id": case["case_id"],
        "source_dataset": case["source_dataset"],
        "question": case["question"],
        "reference_answers": case["reference_answers"],
        "expected_decision": case["expected_decision"],
        "chunking_strategy": strategy,

        "decision": report["decision"],
        "answer": report["answer"],
        "reason": report["reason"],
        "risk_score": report["risk_score"],

        "conflict_score": report["conflict_score"],
        "conflicts": report["conflicts"],
        "claims": report["claims"],
        "citations": report["citations"],
        "retrieved": report["retrieved"],

        "citation_verifications": (
            report["citation_verifications"]
        ),

        "citation_precision": (
            report["citation_precision"]
        ),

        "citation_coverage": (
            report["citation_coverage"]
        ),

        "uncertainty": report.get("uncertainty"),

        "indexed_chunks": indexed_chunks,
        "indexing_latency_ms": indexing_latency_ms,
        "inference_latency_ms": inference_latency_ms,

        **reference_metrics(
            report["answer"],
            case["reference_answers"],
        ),

        **evidence_metrics(
            report["retrieved"],
            case["supporting_documents"],
        ),
    }


def summarize_chunking_results(rows):
    """Summarize coverage, conflicts and evidence retrieval."""

    if not rows:
        raise ValueError("No experiment results")

    total = len(rows)

    def mean(values):

        values = [
            value for value in values
            if value is not None
        ]

        if not values:
            return None

        return sum(values) / len(values)

    accepted = [
        row for row in rows
        if row["decision"] == "answer"
    ]

    answerable = [
        row for row in rows
        if row["expected_decision"] == "answer"
    ]

    unanswerable = [
        row for row in rows
        if row["expected_decision"] == "abstain"
    ]

    conflicts = [
        row for row in rows
        if row["decision"] == "show_conflict"
    ]

    return {
        "questions": total,

        "decisions": dict(Counter(
            row["decision"] for row in rows
        )),

        "coverage": len(accepted) / total,

        "conflict_rate": len(conflicts) / total,

        "decision_accuracy": mean(
            row["decision"]
            == row["expected_decision"]
            for row in rows
        ),

        "answerable_coverage": mean(
            row["decision"] == "answer"
            for row in answerable
        ),

        "unanswerable_abstention_rate": mean(
            row["decision"] == "abstain"
            for row in unanswerable
        ),

        "answers_on_unanswerable_questions": sum(
            row["decision"] == "answer"
            for row in unanswerable
        ),

        "total_detected_conflicts": sum(
            len(row["conflicts"])
            for row in rows
        ),

        "mean_conflict_score": mean(
            row["conflict_score"]
            for row in rows
        ),

        "answerable_exact_match": mean(
            row["exact_match"]
            for row in answerable
        ),

        "answerable_token_f1": mean(
            row["token_f1"]
            for row in answerable
        ),

        "supporting_document_recall": mean(
            row["supporting_document_recall"]
            for row in rows
        ),

        "mrr": mean(
            row["retrieval_reciprocal_rank"]
            for row in rows
        ),

        "complete_evidence_recall": mean(
            row["all_supporting_documents_found"]
            for row in rows
        ),

        "mean_indexed_chunks": mean(
            row["indexed_chunks"]
            for row in rows
        ),

        "mean_indexing_latency_ms": mean(
            row["indexing_latency_ms"]
            for row in rows
        ),

        "mean_inference_latency_ms": mean(
            row["inference_latency_ms"]
            for row in rows
        ),
    }


def compare_chunking_results(character_rows, sentence_rows):
    """Calculate paired differences between configurations."""

    character_ids = [
        row["case_id"] for row in character_rows
    ]

    sentence_ids = [
        row["case_id"] for row in sentence_rows
    ]

    if character_ids != sentence_ids:
        raise ValueError(
            "Both experiments must use identical cases "
            "in identical order"
        )

    original = summarize_chunking_results(
        character_rows
    )

    sentence = summarize_chunking_results(
        sentence_rows
    )

    changed = []

    for before, after in zip(
        character_rows,
        sentence_rows,
    ):

        if before["decision"] != after["decision"]:

            changed.append({
                "case_id": before["case_id"],
                "question": before["question"],
                "expected_decision": (
                    before["expected_decision"]
                ),
                "reference_answers": (
                    before["reference_answers"]
                ),
                "character_decision": before["decision"],
                "sentence_decision": after["decision"],
                "character_answer": before["answer"],
                "sentence_answer": after["answer"],
            })

    return {
        "character_chunking": original,

        "sentence_chunking": sentence,

        "coverage_change": (
            sentence["coverage"]
            - original["coverage"]
        ),

        "conflict_rate_change": (
            sentence["conflict_rate"]
            - original["conflict_rate"]
        ),

        "decision_accuracy_change": (
            sentence["decision_accuracy"]
            - original["decision_accuracy"]
        ),

        "changed_decisions": changed,
    }
 