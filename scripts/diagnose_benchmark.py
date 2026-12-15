
"""Diagnose excessive contradiction detection in FairTrust-RAG."""

import argparse
import json

from collections import Counter
from pathlib import Path

from fairtrust_rag.advanced_pipeline import AdvancedFairTrustRAG
from fairtrust_rag.benchmark import reset_corpus
from fairtrust_rag.benchmark_converters import read_jsonl
from fairtrust_rag.config import Settings
from fairtrust_rag.conflicts import NoOpConflictDetector


def inspect_nli_model(pipeline):

    model = getattr(pipeline.verifier, "model", None)

    underlying_model = getattr(model, "model", None)

    config = getattr(underlying_model, "config", None)

    labels = getattr(config, "id2label", None)

    diagnostics = {
        "model_name": pipeline.settings.verification_model,
        "model_labels": labels,
        "configured_entailment_index": getattr(
            pipeline.verifier,
            "ENTAILMENT_INDEX",
            None,
        ),
        "configured_contradiction_index": getattr(
            pipeline.verifier,
            "CONTRADICTION_INDEX",
            None,
        ),
    }

    print("\nNLI MODEL CONFIGURATION")

    print(json.dumps(diagnostics, indent=2))

    if model is None:
        return diagnostics

    examples = [
        (
            "Paris is the capital of France.",
            "Paris is the capital of France.",
        ),
        (
            "Paris is the capital of France.",
            "Paris is not the capital of France.",
        ),
        (
            "Paris is the capital of France.",
            "Python is a programming language.",
        ),
    ]

    predictions = model.predict(examples)

    if hasattr(predictions, "tolist"):
        predictions = predictions.tolist()

    diagnostics["sanity_checks"] = [
        {
            "premise": premise,
            "hypothesis": hypothesis,
            "raw_scores": [
                float(value) for value in scores
            ],
            "predicted_index": max(
                range(len(scores)),
                key=lambda index: scores[index],
            ),
        }
        for (premise, hypothesis), scores
        in zip(examples, predictions)
    ]

    print("\nNLI SANITY CHECKS")

    print(
        json.dumps(
            diagnostics["sanity_checks"],
            indent=2,
        )
    )

    return diagnostics


def diagnose(pipeline, case):

    reset_corpus(
        pipeline,
        case["contexts"],
    )

    original = pipeline.ask(
        case["question"]
    ).to_dict()

    original_detector = pipeline.conflict_detector

    try:

        # Experimental ablation only.
        # Claim and citation verification remain enabled.
        pipeline.conflict_detector = NoOpConflictDetector()

        ablation = pipeline.ask(
            case["question"]
        ).to_dict()

    finally:

        pipeline.conflict_detector = original_detector

    result = {
        "case_id": case["case_id"],
        "source_dataset": case["source_dataset"],
        "question": case["question"],
        "reference_answers": case["reference_answers"],
        "expected_decision": case["expected_decision"],

        "original_decision": original["decision"],
        "original_reason": original["reason"],
        "original_answer": original["answer"],
        "original_risk": original["risk_score"],
        "original_conflict_score": original["conflict_score"],
        "original_conflicts": original["conflicts"],
        "original_claims": original["claims"],

        "ablation_decision": ablation["decision"],
        "ablation_reason": ablation["reason"],
        "ablation_answer": ablation["answer"],
        "ablation_risk": ablation["risk_score"],
        "ablation_claims": ablation["claims"],

        "ablation_citation_verifications": (
            ablation["citation_verifications"]
        ),

        "ablation_citation_precision": (
            ablation["citation_precision"]
        ),

        "ablation_citation_coverage": (
            ablation["citation_coverage"]
        ),

        "retrieved": original["retrieved"],
    }

    print("\n" + "=" * 70)

    print("Question:", result["question"])
    print("Reference:", result["reference_answers"])
    print("Expected:", result["expected_decision"])
    print("Original:", result["original_decision"])
    print("Ablation:", result["ablation_decision"])
    print("Ablation answer:", result["ablation_answer"])

    print("\nDETECTED CONFLICTS:")

    for conflict in result["original_conflicts"][:3]:

        print(
            json.dumps(
                conflict,
                indent=2,
                ensure_ascii=False,
            )
        )

    print("\nCLAIM VERIFICATION:")

    print(
        json.dumps(
            result["ablation_claims"],
            indent=2,
            ensure_ascii=False,
        )
    )

    return result


def summarize(results):

    total = len(results)

    original_answers = sum(
        item["original_decision"] == "answer"
        for item in results
    )

    ablation_answers = sum(
        item["ablation_decision"] == "answer"
        for item in results
    )

    return {
        "questions": total,

        "original_decisions": dict(Counter(
            item["original_decision"]
            for item in results
        )),

        "ablation_decisions": dict(Counter(
            item["ablation_decision"]
            for item in results
        )),

        "original_coverage": (
            original_answers / total
        ),

        "ablation_coverage": (
            ablation_answers / total
        ),

        "original_decision_accuracy": sum(
            item["original_decision"]
            == item["expected_decision"]
            for item in results
        ) / total,

        "ablation_decision_accuracy": sum(
            item["ablation_decision"]
            == item["expected_decision"]
            for item in results
        ) / total,

        "original_conflicts": sum(
            item["original_decision"] == "show_conflict"
            for item in results
        ),

        "ablation_answers_on_unanswerable_questions": sum(
            item["ablation_decision"] == "answer"
            and item["expected_decision"] == "abstain"
            for item in results
        ),

        "ablation_claim_statuses": dict(Counter(
            claim["status"]
            for item in results
            for claim in item["ablation_claims"]
        )),

        "experiment_only": True,
    }


def main():

    parser = argparse.ArgumentParser(
        description="FairTrust-RAG contradiction diagnostics"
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
        default="results/conflict_diagnostics.json",
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive")

    settings = Settings.from_json(args.config)

    if not settings.conflict_detection_enabled:
        parser.error(
            "Original conflict detection must be enabled"
        )

    if settings.verification_provider != "nli":
        parser.error("NLI verification is required")

    if not settings.citation_verification_enabled:
        parser.error("Citation verification is required")

    cases = read_jsonl(args.dataset)[:args.limit]

    if not cases:
        parser.error("No benchmark cases found")

    pipeline = AdvancedFairTrustRAG(settings)

    model_diagnostics = inspect_nli_model(pipeline)

    results = [
        diagnose(pipeline, case)
        for case in cases
    ]

    summary = summarize(results)

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open("x", encoding="utf-8") as handle:

        json.dump(
            {
                "model_diagnostics": model_diagnostics,
                "summary": summary,
                "results": results,
            },
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\nDIAGNOSTIC SUMMARY")

    print(json.dumps(summary, indent=2))

    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
