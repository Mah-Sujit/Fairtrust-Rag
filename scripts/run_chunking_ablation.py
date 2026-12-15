
"""Run a controlled sentence-chunking ablation."""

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
    compare_chunking_results,
)
from fairtrust_rag.config import Settings


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare character and sentence chunking"
        )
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
        default="results/chunking_ablation.json",
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive")

    output = Path(args.output)

    if output.exists():
        parser.error(
            f"Output already exists: {output}. "
            "Choose a new output filename."
        )

    dataset = Path(args.dataset)

    cases = read_jsonl(dataset)[:args.limit]

    if not cases:
        parser.error("No benchmark questions found")

    settings = Settings.from_json(args.config)

    if not settings.conflict_detection_enabled:
        parser.error(
            "Conflict detection must remain enabled"
        )

    if settings.verification_provider != "nli":
        parser.error(
            "NLI verification must remain enabled"
        )

    if not settings.citation_verification_enabled:
        parser.error(
            "Citation verification must remain enabled"
        )

    pipeline = AdvancedFairTrustRAG(settings)

    character_results = []

    sentence_results = []

    for index, case in enumerate(cases, 1):

        strategies = (
            ("character", "sentence")
            if index % 2 == 1
            else ("sentence", "character")
        )

        pair = {}

        for strategy in strategies:

            pair[strategy] = run_chunking_case(
                pipeline,
                case,
                strategy,
            )

        before = pair["character"]
        after = pair["sentence"]

        character_results.append(before)
        sentence_results.append(after)

        print("\n" + "=" * 70)

        print(
            f"{index}/{len(cases)} "
            f"{case['case_id']}"
        )

        print("Question:", case["question"])

        print(
            "Expected:",
            case["expected_decision"],
        )

        print(
            "Character:",
            before["decision"],
        )

        print(
            "Sentence:",
            after["decision"],
        )

        print(
            "Character conflict pairs:",
            len(before["conflicts"]),
        )

        print(
            "Sentence conflict pairs:",
            len(after["conflicts"]),
        )

        print(
            "Sentence answer:",
            after["answer"],
        )

    comparison = compare_chunking_results(
        character_results,
        sentence_results,
    )

    payload = {
        "experiment": (
            "sentence_chunking_ablation_v1"
        ),

        "dataset": str(dataset),

        "dataset_sha256": hashlib.sha256(
            dataset.read_bytes()
        ).hexdigest(),

        "settings": asdict(settings),

        "execution_order": "alternating",

        "comparison": comparison,

        "character_results": character_results,

        "sentence_results": sentence_results,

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

    print("\nCHUNKING ABLATION SUMMARY")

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
