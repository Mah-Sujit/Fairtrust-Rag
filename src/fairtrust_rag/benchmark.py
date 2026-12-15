
"""Isolated-context QA benchmark execution."""

import time

from collections import Counter

from .calibration import configuration_signature
from .evaluation import exact_match, token_f1
from .hybrid import HybridRetriever
from .ingestion import chunk_documents
from .models import Document
from .retrieval import InMemoryVectorStore


def reset_corpus(pipeline, contexts):

    documents = []

    for context in contexts:

        documents.append(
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
        )

    chunks = chunk_documents(
        documents,
        pipeline.settings.chunk_size,
        pipeline.settings.chunk_overlap,
    )

    if not chunks:
        raise ValueError("No benchmark evidence")

    # Reuse the loaded embedding model.
    store = InMemoryVectorStore(
        pipeline.store.embedder
    )

    store.add(chunks)

    pipeline.store = store

    if pipeline.settings.retrieval_mode == "semantic":

        pipeline.retriever = store

    else:

        pipeline.retriever = HybridRetriever(
            vector_store=store,
            mode=pipeline.settings.retrieval_mode,
            candidate_k=(
                pipeline.settings.hybrid_candidate_k
            ),
            rrf_k=pipeline.settings.rrf_k,
        )

    return len(chunks)


def reference_metrics(answer, references):

    if not references:
        return {
            "exact_match": None,
            "token_f1": None,
        }

    return {
        "exact_match": max(
            exact_match(answer, reference)
            for reference in references
        ),

        "token_f1": max(
            token_f1(answer, reference)
            for reference in references
        ),
    }


def evidence_metrics(
    retrieved,
    supporting_documents,
):

    gold = set(supporting_documents)

    if not gold:

        return {
            "supporting_document_recall": None,
            "retrieval_reciprocal_rank": None,
            "all_supporting_documents_found": None,
        }

    sources = list(dict.fromkeys(
        item["source"]
        for item in retrieved
    ))

    found = set(sources) & gold

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, source in enumerate(
                sources,
                start=1,
            )
            if source in gold
        ),
        0.0,
    )

    return {
        "supporting_document_recall": (
            len(found) / len(gold)
        ),

        "retrieval_reciprocal_rank": (
            reciprocal_rank
        ),

        "all_supporting_documents_found": (
            found == gold
        ),
    }


def run_case(pipeline, case):

    started = time.perf_counter()

    indexed_chunks = reset_corpus(
        pipeline,
        case["contexts"],
    )

    indexing_latency_ms = (
        time.perf_counter() - started
    ) * 1000

    started = time.perf_counter()

    # Only the question is passed to the pipeline.
    report = pipeline.ask(
        case["question"]
    ).to_dict()

    inference_latency_ms = (
        time.perf_counter() - started
    ) * 1000

    atomic_enabled = getattr(
        pipeline,
        "atomic_decomposition_enabled",
        False,
    )

    has_uncertainty = (
        report.get("uncertainty") is not None
    )

    signature = (
        configuration_signature(
            pipeline.settings,
            atomic_enabled,
        )
        if has_uncertainty else None
    )

    return {
        "case_id": case["case_id"],

        "question": case["question"],

        "group": case["group"],

        "source_dataset": case["source_dataset"],

        "experimental_split": (
            case["experimental_split"]
        ),

        "question_type": case["question_type"],

        "evidence_condition": (
            case["evidence_condition"]
        ),

        "gold_answer": case["gold_answer"],

        "reference_answers": (
            case["reference_answers"]
        ),

        "expected_decision": (
            case["expected_decision"]
        ),

        "configuration_signature": signature,

        "decision": report["decision"],

        "answer": report["answer"],

        "reason": report["reason"],

        "risk_score": report["risk_score"],

        "citations": report["citations"],

        "retrieved": report["retrieved"],

        "claims": report["claims"],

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

        "retrieval_score_scope": report.get(
            "retrieval_score_scope",
            "standard",
        ),

        "retrieval_attempts": (
            report["retrieval_attempts"]
        ),

        "contexts": case["contexts"],

        "supporting_documents": (
            case["supporting_documents"]
        ),

        "supporting_facts": (
            case["supporting_facts"]
        ),

        "indexed_chunks": indexed_chunks,

        "indexing_latency_ms": indexing_latency_ms,

        "latency_ms": inference_latency_ms,

        # Independent annotation required.
        "error_label": None,

        "annotation_notes": "",

        **reference_metrics(
            report["answer"],
            case["reference_answers"],
        ),

        **evidence_metrics(
            report["retrieved"],
            case["supporting_documents"],
        ),
    }


def summarize_benchmark(rows):

    def mean(values):

        values = [
            value for value in values
            if value is not None
        ]

        return (
            sum(values) / len(values)
            if values else None
        )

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

    annotated = [
        row for row in accepted
        if type(row.get("error_label")) is int
        and row["error_label"] in (0, 1)
    ]

    return {
        "questions": len(rows),

        "datasets": dict(Counter(
            row["source_dataset"]
            for row in rows
        )),

        "decisions": dict(Counter(
            row["decision"]
            for row in rows
        )),

        "coverage": mean(
            row["decision"] == "answer"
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

        "decision_accuracy": mean(
            row["decision"] == row["expected_decision"]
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

        "mean_latency_ms": mean(
            row["latency_ms"]
            for row in rows
        ),

        "mean_indexing_latency_ms": mean(
            row["indexing_latency_ms"]
            for row in rows
        ),

        "annotated_answers": len(annotated),

        "eligible_calibration_answers": sum(
            row["retrieval_score_scope"] == "standard"
            and row["uncertainty"] is not None
            for row in accepted
        ),

        "independent_selective_error_rate": (
            mean(row["error_label"] for row in annotated)
            if accepted and len(annotated) == len(accepted)
            else None
        ),
    }
