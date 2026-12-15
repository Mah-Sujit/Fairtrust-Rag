
"""Compare FairTrust-RAG retrieval configurations."""

import argparse
import json
import platform
import sys

from dataclasses import asdict, replace
from pathlib import Path

from fairtrust_rag.config import Settings
from fairtrust_rag.deduplication import (
    DeduplicatingAnswerGenerator,
    SemanticDeduplicator,
)
from fairtrust_rag.evaluation import (
    load_cases,
    run_evaluation,
)
from fairtrust_rag.pipeline import FairTrustRAG


def run_experiment(
    name,
    settings,
    documents,
    cases,
    deduplicate=False,
):

    print(f"\nRunning: {name}")

    pipeline = FairTrustRAG(settings)

    chunk_count = pipeline.ingest(documents)

    if chunk_count == 0:
        raise ValueError("No documents were indexed")

    if deduplicate:

        if settings.generation_provider != "extractive":
            raise ValueError(
                "This pilot requires extractive generation"
            )

        if settings.verification_provider != "nli":
            raise ValueError(
                "Semantic deduplication requires NLI"
            )

        deduplicator = SemanticDeduplicator(
            embedder=pipeline.store.embedder,
            verifier=pipeline.verifier,
            minimum_similarity=0.90,
            minimum_entailment=0.90,
        )

        pipeline.generator = (
            DeduplicatingAnswerGenerator(
                pipeline.generator,
                deduplicator,
            )
        )

    evaluation = run_evaluation(
        pipeline,
        cases,
    )

    result = {
        "experiment": name,
        "settings": asdict(settings),
        "deduplication_enabled": deduplicate,
        "deduplication_thresholds": (
            {
                "similarity": 0.90,
                "entailment": 0.90,
            }
            if deduplicate else None
        ),
        "indexed_chunks": chunk_count,
        **evaluation,
    }

    print(json.dumps(
        evaluation["summary"],
        indent=2,
    ))

    return result


def main():

    parser = argparse.ArgumentParser(
        description="FairTrust-RAG comparative pilot"
    )

    parser.add_argument(
        "--documents",
        required=True,
    )

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--config",
        default="configs/default.json",
    )

    parser.add_argument(
        "--output",
        default="results/research_pilot.json",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    settings = Settings.from_json(
        args.config
    )

    if settings.generation_provider != "extractive":
        parser.error(
            "Use an extractive configuration for this pilot"
        )

    if settings.verification_provider != "nli":
        parser.error(
            "Use NLI verification for this pilot"
        )

    cases = load_cases(args.dataset)

    if args.limit is not None:

        if args.limit <= 0:
            parser.error("--limit must be positive")

        cases = cases[:args.limit]

    if not cases:
        parser.error("No evaluation cases available")

    configurations = [
        (
            "semantic_baseline",
            replace(
                settings,
                retrieval_mode="semantic",
                reranking_enabled=False,
            ),
            False,
        ),
        (
            "bm25_baseline",
            replace(
                settings,
                retrieval_mode="bm25",
                reranking_enabled=False,
            ),
            False,
        ),
        (
            "hybrid_rrf",
            replace(
                settings,
                retrieval_mode="hybrid",
                reranking_enabled=False,
            ),
            False,
        ),
        (
            "hybrid_reranking",
            replace(
                settings,
                retrieval_mode="hybrid",
                reranking_enabled=True,
            ),
            False,
        ),
        (
            "hybrid_reranking_deduplication",
            replace(
                settings,
                retrieval_mode="hybrid",
                reranking_enabled=True,
            ),
            True,
        ),
    ]

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "documents": args.documents,
        "dataset": args.dataset,
        "case_ids": [
            case.case_id
            for case in cases
        ],
        "experiments": [],
    }

    for name, config, deduplicate in configurations:

        result = run_experiment(
            name,
            config,
            args.documents,
            cases,
            deduplicate,
        )

        report["experiments"].append(result)

        # Save after every completed experiment.
        output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

    print("\nCOMPARISON")
    print("-" * 75)

    for experiment in report["experiments"]:

        summary = experiment["summary"]

        print(
            experiment["experiment"],
            {
                "accuracy": summary["answer_accuracy"],
                "coverage": summary["coverage"],
                "f1": summary["token_f1"],
                "recall": summary["supporting_document_recall"],
                "latency_ms": summary["mean_latency_ms"],
            },
        )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
