
"""Compare original and contextual conflict detectors."""

import argparse
import hashlib
import json

from dataclasses import asdict
from pathlib import Path

from fairtrust_rag.advanced_pipeline import (
    AdvancedFairTrustRAG,
)
from fairtrust_rag.benchmark_converters import (
    read_jsonl,
)
from fairtrust_rag.chunking_ablation import (
    run_chunking_case,
    summarize_chunking_results,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.contextual_conflicts import (
    ContextualConflictDetector,
)


def main():

    parser = argparse.ArgumentParser(
        description="Context-aware conflict ablation"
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
        "--limit",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--output",
        default="results/contextual_conflict_ablation.json",
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive")

    output = Path(args.output)

    if output.exists():
        parser.error(
            "Output already exists. Choose a new filename."
        )

    dataset = Path(args.dataset)

    cases = read_jsonl(dataset)[:args.limit]

    if not cases:
        parser.error("No benchmark questions")

    settings = Settings.from_json(
        args.config
    )

    if not settings.conflict_detection_enabled:
        parser.error("Conflict detection must be enabled")

    if settings.verification_provider != "nli":
        parser.error("NLI verification is required")

    if not settings.citation_verification_enabled:
        parser.error("Citation verification is required")

    pipeline = AdvancedFairTrustRAG(settings)

    original_detector = pipeline.conflict_detector

    contextual_detector = ContextualConflictDetector(
        cross_encoder=original_detector.model,
        minimum_confidence=(
            original_detector.minimum_confidence
        ),
        minimum_lexical_overlap=(
            original_detector.minimum_lexical_overlap
        ),
        max_pairs=original_detector.max_pairs,
    )

    detectors = {
        "original": original_detector,
        "contextual": contextual_detector,
    }

    results = {
        "original": [],
        "contextual": [],
    }

    try:

        for index, case in enumerate(cases, 1):

            order = (
                ("original", "contextual")
                if index % 2
                else ("contextual", "original")
            )

            pair = {}

            for name in order:

                pipeline.conflict_detector = (
                    detectors[name]
                )

                result = run_chunking_case(
                    pipeline,
                    case,
                    "sentence",
                )

                result["conflict_detector"] = name

                pair[name] = result

                results[name].append(result)

            print("\n" + "=" * 70)

            print(
                f"{index}/{len(cases)} "
                f"{case['case_id']}"
            )

            print("Question:", case["question"])

            print("Expected:", case["expected_decision"])

            for name in ("original", "contextual"):

                row = pair[name]

                print(
                    f"{name}: {row['decision']}"
                )

                print(
                    f"Conflict pairs: "
                    f"{len(row['conflicts'])}"
                )

                print("Answer:", row["answer"])

    finally:

        pipeline.conflict_detector = original_detector

    original = summarize_chunking_results(
        results["original"]
    )

    contextual = summarize_chunking_results(
        results["contextual"]
    )

    changed = []

    for before, after in zip(
        results["original"],
        results["contextual"],
    ):

        if before["decision"] != after["decision"]:

            changed.append({
                "case_id": before["case_id"],
                "question": before["question"],
                "reference_answers": (
                    before["reference_answers"]
                ),
                "expected_decision": (
                    before["expected_decision"]
                ),
                "original_decision": (
                    before["decision"]
                ),
                "contextual_decision": (
                    after["decision"]
                ),
                "contextual_answer": (
                    after["answer"]
                ),
            })

    comparison = {
        "original_detector": original,

        "contextual_detector": contextual,

        "coverage_change": (
            contextual["coverage"]
            - original["coverage"]
        ),

        "conflict_rate_change": (
            contextual["conflict_rate"]
            - original["conflict_rate"]
        ),

        "decision_accuracy_change": (
            contextual["decision_accuracy"]
            - original["decision_accuracy"]
        ),

        "changed_decisions": changed,
    }

    payload = {
        "experiment": "contextual_conflict_ablation_v1",

        "dataset": str(dataset),

        "dataset_sha256": hashlib.sha256(
            dataset.read_bytes()
        ).hexdigest(),

        "settings": asdict(settings),

        "chunking_strategy": "sentence",

        "execution_order": "alternating",

        "comparison": comparison,

        "results": results,

        "experiment_only": True,
    }

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\nCONFLICT ABLATION SUMMARY")

    print(
        json.dumps(
            comparison,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
