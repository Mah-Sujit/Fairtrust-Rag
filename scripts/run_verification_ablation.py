
"""Evaluate contextual claim verification."""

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
from fairtrust_rag.contextual_verification import (
    ContextualEvidenceVerifier,
)
from fairtrust_rag.models import (
    Chunk,
    SearchResult,
)


CONTROLS = [
    {
        "name": "explicit_negation",
        "claim": "Alice Morgan is a doctor.",
        "other": "Alice Morgan is not a doctor.",
        "expected_conflict": True,
    },
    {
        "name": "different_birth_year",
        "claim": "Alice Morgan was born in 1985.",
        "other": "Alice Morgan was born in 1990.",
        "expected_conflict": True,
    },
    {
        "name": "different_people",
        "claim": "Alice Morgan is a doctor.",
        "other": "Daniel Brooks is a lawyer.",
        "expected_conflict": False,
    },
    {
        "name": "different_people_with_negation",
        "claim": "Alice Morgan is a doctor.",
        "other": "Daniel Brooks is not a doctor.",
        "expected_conflict": False,
    },
    {
        "name": "different_temporal_scopes",
        "claim": (
            "In 2010, Alice Morgan was a student."
        ),
        "other": (
            "In 2020, Alice Morgan was a doctor."
        ),
        "expected_conflict": False,
    },
]


def make_evidence(identifier, text):

    return SearchResult(
        chunk=Chunk(
            chunk_id=identifier,
            document_id=identifier,
            text=text,
            source=f"{identifier}.txt",
        ),
        score=1.0,
    )


def run_controls(detectors, verifiers):

    results = []

    for control in CONTROLS:

        evidence = [
            make_evidence(
                "control_claim",
                control["claim"],
            ),
            make_evidence(
                "control_other",
                control["other"],
            ),
        ]

        row = dict(control)

        row["detectors"] = {}
        row["verifiers"] = {}

        expected_status = (
            "contradicted"
            if control["expected_conflict"]
            else "supported"
        )

        for name, detector in detectors.items():

            score, conflicts = detector.detect(
                evidence
            )

            row["detectors"][name] = {
                "score": float(score),

                "conflict_detected": bool(
                    conflicts
                ),

                "correct": (
                    bool(conflicts)
                    == control["expected_conflict"]
                ),
            }

        for name, verifier in verifiers.items():

            verification = verifier.verify(
                [control["claim"]],
                evidence,
            )[0]

            row["verifiers"][name] = {
                "status": verification.status,

                "support_score": float(
                    verification.support_score
                ),

                "correct": (
                    verification.status
                    == expected_status
                ),
            }

        results.append(row)

    return results


def summarize_controls(results):

    summary = {}

    for component in (
        "detectors",
        "verifiers",
    ):

        summary[component] = {}

        for name in (
            "original",
            "contextual",
        ):

            positive = [
                row
                for row in results
                if row["expected_conflict"]
            ]

            negative = [
                row
                for row in results
                if not row["expected_conflict"]
            ]

            summary[component][name] = {

                "positive_controls_passed": sum(
                    row[component][name]["correct"]
                    for row in positive
                ),

                "positive_controls_total": len(
                    positive
                ),

                "negative_controls_passed": sum(
                    row[component][name]["correct"]
                    for row in negative
                ),

                "negative_controls_total": len(
                    negative
                ),
            }

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Contextual verification ablation"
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
        default=(
            "results/verification_ablation.json"
        ),
    )

    args = parser.parse_args()

    if args.limit < 1:

        parser.error(
            "--limit must be positive"
        )

    output = Path(args.output)

    if output.exists():

        parser.error(
            f"Output already exists: {output}. "
            "Choose a different filename."
        )

    settings = Settings.from_json(
        args.config
    )

    if settings.verification_provider != "nli":

        parser.error(
            "NLI verification is required"
        )

    if not settings.conflict_detection_enabled:

        parser.error(
            "Conflict detection is required"
        )

    if not settings.citation_verification_enabled:

        parser.error(
            "Citation verification is required"
        )

    dataset = Path(args.dataset)

    cases = read_jsonl(
        dataset
    )[:args.limit]

    if not cases:

        parser.error(
            "No benchmark cases found"
        )

    pipeline = AdvancedFairTrustRAG(
        settings
    )

    original_detector = (
        pipeline.conflict_detector
    )

    original_verifier = (
        pipeline.verifier
    )

    contextual_detector = (
        ContextualConflictDetector(
            cross_encoder=(
                original_detector.model
            ),

            minimum_confidence=(
                original_detector
                .minimum_confidence
            ),

            minimum_lexical_overlap=(
                original_detector
                .minimum_lexical_overlap
            ),

            max_pairs=(
                original_detector.max_pairs
            ),
        )
    )

    contextual_verifier = (
        ContextualEvidenceVerifier(

            model_name=(
                settings.verification_model
            ),

            cross_encoder=(
                original_verifier.model
            ),

            minimum_confidence=(
                original_verifier
                .minimum_confidence
            ),
        )
    )

    verifiers = {
        "original": original_verifier,
        "contextual": contextual_verifier,
    }

    controls = run_controls(
        {
            "original": original_detector,
            "contextual": contextual_detector,
        },

        verifiers,
    )

    control_summary = summarize_controls(
        controls
    )

    print(
        "\nREAL-MODEL CONTRADICTION CONTROLS"
    )

    print(
        json.dumps(
            control_summary,
            indent=2,
        )
    )

    results = {
        "original": [],
        "contextual": [],
    }

    try:

        # Both configurations use sentence-aware
        # chunking and the contextual detector.
        # Only the claim verifier changes.

        pipeline.conflict_detector = (
            contextual_detector
        )

        for index, case in enumerate(
            cases,
            1,
        ):

            order = (
                ("original", "contextual")
                if index % 2
                else ("contextual", "original")
            )

            pair = {}

            for name in order:

                pipeline.verifier = (
                    verifiers[name]
                )

                result = run_chunking_case(
                    pipeline,
                    case,
                    "sentence",
                )

                result["claim_verifier"] = name

                pair[name] = result

                results[name].append(
                    result
                )

            print("\n" + "=" * 65)

            print(
                f"{index}/{len(cases)} "
                f"{case['case_id']}"
            )

            print(
                "Question:",
                case["question"],
            )

            print(
                "Reference:",
                case["reference_answers"],
            )

            print(
                "Expected:",
                case["expected_decision"],
            )

            for name in (
                "original",
                "contextual",
            ):

                row = pair[name]

                print(
                    f"\n{name}: "
                    f"{row['decision']}"
                )

                print(
                    "Reason:",
                    row["reason"],
                )

                print(
                    "Answer:",
                    row["answer"],
                )

                print(
                    "Claims:",
                    json.dumps(
                        row["claims"],
                        indent=2,
                        ensure_ascii=False,
                    ),
                )

    finally:

        pipeline.verifier = (
            original_verifier
        )

        pipeline.conflict_detector = (
            original_detector
        )

    comparison = {
        name: summarize_chunking_results(
            rows
        )
        for name, rows in results.items()
    }

    payload = {

        "experiment": (
            "contextual_verification_v1"
        ),

        "dataset": str(dataset),

        "dataset_sha256": hashlib.sha256(
            dataset.read_bytes()
        ).hexdigest(),

        "settings": asdict(settings),

        "chunking_strategy": "sentence",

        "conflict_detector": "contextual",

        "execution_order": "alternating",

        "controls": controls,

        "control_summary": control_summary,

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

    print(
        "\nVERIFICATION ABLATION SUMMARY"
    )

    print(
        json.dumps(
            comparison,
            indent=2,
        )
    )

    print(
        f"\nSaved to: {output}"
    )


if __name__ == "__main__":

    main()
