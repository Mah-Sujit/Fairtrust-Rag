
"""Regression tests for isolated benchmark experiments."""

import json

import pytest

from fairtrust_rag.benchmark import (
    evidence_metrics,
    reference_metrics,
    reset_corpus,
    run_case,
    summarize_benchmark,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.benchmark_converters import (
    convert_hotpotqa,
    convert_squad_v2,
    make_context,
    read_jsonl,
    sample_cases,
    write_jsonl,
)
from fairtrust_rag.dataset_splitter import (
    split_dataset,
    validate_splits,
)
from fairtrust_rag.pipeline import FairTrustRAG


def make_case(index, shared=None):

    context = make_context(
        f"Document {index}",
        (
            shared if shared is not None
            else f"Unique evidence for case {index}."
        ),
        "test",
    )

    return {
        "case_id": f"case_{index}",

        "question": f"What is case {index}?",

        "source_dataset": "test",

        "question_type": "definition",

        "group": "all",

        "gold_answer": str(index),

        "reference_answers": [str(index)],

        "expected_decision": "answer",

        "evidence_condition": "answerable",

        "contexts": [context],

        "supporting_facts": [],

        "supporting_documents": [
            context["source"]
        ],

        "split_group_keys": [
            context["context_fingerprint"]
        ],
    }


def test_hotpot_conversion(tmp_path):

    path = tmp_path / "hotpot.json"

    path.write_text(
        json.dumps([
            {
                "_id": "h1",

                "question": (
                    "What is the capital of the "
                    "country where Lyon is located?"
                ),

                "answer": "Paris",

                "type": "bridge",

                "level": "medium",

                "context": [
                    [
                        "Lyon",
                        ["Lyon is located in France."],
                    ],
                    [
                        "France",
                        ["The capital of France is Paris."],
                    ],
                ],

                "supporting_facts": [
                    ["Lyon", 0],
                    ["France", 0],
                ],
            }
        ]),
        encoding="utf-8",
    )

    cases = convert_hotpotqa(path)

    assert len(cases) == 1

    assert cases[0]["gold_answer"] == "Paris"

    assert len(
        cases[0]["supporting_documents"]
    ) == 2

    assert len(
        cases[0]["supporting_facts"]
    ) == 2


def test_squad_conversion(tmp_path):

    path = tmp_path / "squad.json"

    payload = {
        "data": [
            {
                "title": "France",

                "paragraphs": [
                    {
                        "context": (
                            "Paris is the capital of France."
                        ),

                        "qas": [
                            {
                                "id": "s1",

                                "question": (
                                    "What is the capital "
                                    "of France?"
                                ),

                                "is_impossible": False,

                                "answers": [
                                    {
                                        "text": "Paris",
                                        "answer_start": 0,
                                    }
                                ],
                            },
                            {
                                "id": "s2",

                                "question": (
                                    "Who founded Paris?"
                                ),

                                "is_impossible": True,

                                "answers": [],
                            },
                        ],
                    }
                ],
            }
        ],
    }

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    cases = convert_squad_v2(path)

    assert len(cases) == 2

    assert cases[0]["expected_decision"] == "answer"

    assert cases[1]["expected_decision"] == "abstain"

    assert cases[1]["gold_answer"] is None

    assert (
        cases[0]["split_group_keys"]
        == cases[1]["split_group_keys"]
    )


def test_context_fingerprints():

    first = make_context(
        "First",
        "Paris is the capital.",
        "test",
    )

    second = make_context(
        "Second",
        "Paris   is the capital.",
        "test",
    )

    assert (
        first["context_fingerprint"]
        == second["context_fingerprint"]
    )


def test_grouped_split_no_leakage():

    cases = [
        make_case(index)
        for index in range(20)
    ]

    cases[0] = make_case(
        0,
        "Shared context.",
    )

    cases[1] = make_case(
        1,
        "Shared context.",
    )

    splits = split_dataset(
        cases,
        seed=42,
    )

    validate_splits(splits)

    locations = {
        case["case_id"]: split
        for split, records in splits.items()
        for case in records
    }

    assert (
        locations["case_0"]
        == locations["case_1"]
    )

    assert sum(
        len(records)
        for records in splits.values()
    ) == 20


def test_split_is_reproducible():

    cases = [
        make_case(index)
        for index in range(20)
    ]

    assert (
        split_dataset(cases, seed=42)
        == split_dataset(cases, seed=42)
    )


def test_explicit_context_leakage_rejected():

    first = make_case(
        1,
        "Identical shared evidence.",
    )

    second = make_case(
        2,
        "Identical shared evidence.",
    )

    with pytest.raises(ValueError):

        validate_splits({
            "train": [first],
            "test": [second],
        })


def test_duplicate_case_ids_rejected():

    case = make_case(1)

    with pytest.raises(ValueError):

        split_dataset([
            case,
            case,
            make_case(2),
        ])


def test_balanced_squad_sampling():

    hotpot = [
        make_case(index)
        for index in range(5)
    ]

    squad = [
        make_case(index)
        for index in range(10, 20)
    ]

    for index, case in enumerate(squad):

        case["expected_decision"] = (
            "answer"
            if index % 2 == 0
            else "abstain"
        )

    selected = sample_cases(
        hotpot,
        squad,
        hotpot_count=2,
        squad_count=4,
        seed=42,
    )

    assert len(selected) == 6

    assert sum(
        case["expected_decision"] == "abstain"
        for case in selected
    ) == 2


def test_jsonl_roundtrip(tmp_path):

    path = tmp_path / "test.jsonl"

    cases = [
        make_case(1),
        make_case(2),
    ]

    write_jsonl(path, cases)

    assert read_jsonl(path) == cases

    with pytest.raises(FileExistsError):

        write_jsonl(path, cases)


def test_best_reference_metrics():

    metrics = reference_metrics(
        "Paris",
        ["City of Paris", "Paris"],
    )

    assert metrics["exact_match"] == 1.0

    assert metrics["token_f1"] == 1.0


def test_no_reference_metrics():

    metrics = reference_metrics(
        None,
        [],
    )

    assert metrics["exact_match"] is None

    assert metrics["token_f1"] is None


def test_supporting_document_recall():

    retrieved = [
        {"source": "other.txt"},
        {"source": "gold.txt"},
    ]

    metrics = evidence_metrics(
        retrieved,
        ["gold.txt", "missing.txt"],
    )

    assert metrics[
        "supporting_document_recall"
    ] == 0.5

    assert metrics[
        "retrieval_reciprocal_rank"
    ] == 0.5

    assert (
        metrics["all_supporting_documents_found"]
        is False
    )


def test_context_isolation():

    pipeline = FairTrustRAG(
        Settings(
            embedding_provider="hashing",
            retrieval_mode="semantic",
        )
    )

    first = make_context(
        "Python",
        "Python is a programming language.",
        "test",
    )

    second = make_context(
        "France",
        "Paris is the capital of France.",
        "test",
    )

    reset_corpus(
        pipeline,
        [first],
    )

    assert len(pipeline.store) == 1

    reset_corpus(
        pipeline,
        [second],
    )

    assert len(pipeline.store) == 1

    assert all(
        chunk.source == second["source"]
        for chunk in pipeline.store.chunks
    )


def test_benchmark_result_schema():

    pipeline = FairTrustRAG(Settings())

    case = make_case(1)

    case["experimental_split"] = "train"

    row = run_case(
        pipeline,
        case,
    )

    assert row["case_id"] == "case_1"

    assert row["error_label"] is None

    assert "decision" in row

    assert "latency_ms" in row

    assert "configuration_signature" in row


def test_unannotated_errors_not_reported():

    row = {
        "source_dataset": "test",
        "decision": "answer",
        "expected_decision": "answer",
        "exact_match": 1.0,
        "token_f1": 1.0,
        "supporting_document_recall": 1.0,
        "retrieval_reciprocal_rank": 1.0,
        "all_supporting_documents_found": True,
        "latency_ms": 10.0,
        "indexing_latency_ms": 5.0,
        "retrieval_score_scope": "standard",
        "uncertainty": {},
        "error_label": None,
    }

    summary = summarize_benchmark([row])

    assert summary[
        "independent_selective_error_rate"
    ] is None

    row["error_label"] = 1

    summary = summarize_benchmark([row])

    assert summary[
        "independent_selective_error_rate"
    ] == 1.0
