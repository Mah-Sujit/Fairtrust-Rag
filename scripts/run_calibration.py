
"""Collect, train and evaluate calibration experiments."""

import argparse
import hashlib
import json

from pathlib import Path

from fairtrust_rag.advanced_pipeline import (
    AdvancedFairTrustRAG,
)
from fairtrust_rag.calibrated_pipeline import (
    CalibratedFairTrustRAG,
)
from fairtrust_rag.calibration import (
    CalibrationModel,
    configuration_signature,
    eligible,
    evaluate_calibrator,
    fit_calibrator,
    labelled_samples,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.evaluation import load_cases


def read_rows(path):

    rows = []

    with Path(path).open(
        encoding="utf-8"
    ) as handle:

        for line in handle:

            if line.strip():
                rows.append(json.loads(line))

    return rows


def write_json(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def question_key(question):

    normalized = " ".join(
        question.casefold().split()
    ).rstrip("?")

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def split_keys(rows):

    ids = set()
    questions = set()

    for row in rows:

        identifier = row["case_id"]

        key = question_key(
            row["question"]
        )

        if identifier in ids or key in questions:

            raise ValueError(
                "Duplicate question or case ID "
                f"within split: {identifier}"
            )

        ids.add(identifier)
        questions.add(key)

    return {
        "case_ids": sorted(ids),
        "question_keys": sorted(questions),
    }


def assert_disjoint(left, right):

    for name in (
        "case_ids",
        "question_keys",
    ):

        overlap = (
            set(left[name])
            & set(right[name])
        )

        if overlap:
            raise ValueError(
                f"Dataset leakage detected: {name}"
            )


def check_settings(settings):

    if settings.verification_provider != "nli":
        raise ValueError(
            "Use an NLI configuration"
        )

    if not settings.citation_verification_enabled:
        raise ValueError(
            "Enable citation verification"
        )


def collect(args):

    settings = Settings.from_json(
        args.config
    )

    check_settings(settings)

    pipeline = AdvancedFairTrustRAG(settings)

    if pipeline.ingest(args.documents) == 0:
        raise ValueError("No documents indexed")

    signature = configuration_signature(
        settings,
        pipeline.atomic_decomposition_enabled,
    )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cases = load_cases(args.dataset)

    # Exclusive creation prevents overwriting
    # existing human annotations.
    with output.open(
        "x",
        encoding="utf-8",
    ) as handle:

        for index, case in enumerate(cases, 1):

            report = pipeline.ask(
                case.question
            ).to_dict()

            row = {
                "case_id": case.case_id,

                "question": case.question,

                "group": case.group,

                "gold_answer": case.gold_answer,

                "expected_decision": (
                    case.expected_decision
                ),

                "configuration_signature": signature,

                "decision": report["decision"],

                "answer": report["answer"],

                "citations": report["citations"],

                "retrieved": report["retrieved"],

                "uncertainty": report["uncertainty"],

                "retrieval_score_scope": (
                    report["retrieval_score_scope"]
                ),

                # Must be assigned independently.
                "error_label": None,

                "annotation_notes": "",
            }

            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )

            handle.flush()

            print(
                f"{index}/{len(cases)} "
                f"{case.case_id}: {row['decision']}"
            )

    print(f"\nCollected: {output}")


def require_holdout_labels(
    rows,
    signature,
):

    samples = labelled_samples(
        rows,
        signature,
    )

    labels = [
        label
        for _, label in samples
    ]

    if len(labels) < 30:
        raise ValueError(
            "Need at least 30 eligible "
            "labelled holdout answers"
        )

    if (
        labels.count(0) < 5
        or labels.count(1) < 5
    ):
        raise ValueError(
            "Holdout data needs at least five "
            "examples of each label"
        )


def fit(args):

    training = read_rows(args.train)

    validation = read_rows(args.validation)

    if not training or not validation:
        raise ValueError(
            "Training and validation data required"
        )

    train_keys = split_keys(training)

    validation_keys = split_keys(validation)

    assert_disjoint(
        train_keys,
        validation_keys,
    )

    signature = training[0][
        "configuration_signature"
    ]

    require_holdout_labels(
        validation,
        signature,
    )

    model = fit_calibrator(
        training,
        signature,
    )

    metrics = evaluate_calibrator(
        model,
        validation,
        args.threshold,
    )

    artifact = {
        "model": model.to_dict(),

        "threshold": args.threshold,

        "training_keys": train_keys,

        "validation_keys": validation_keys,

        "validation_metrics": metrics,
    }

    write_json(args.output, artifact)

    print(
        json.dumps(metrics, indent=2)
    )

    print(f"\nModel saved: {args.output}")


def evaluate(args):

    artifact = read_json(args.model)

    model = CalibrationModel.from_dict(
        artifact["model"]
    )

    test = read_rows(args.test)

    test_keys = split_keys(test)

    assert_disjoint(
        artifact["training_keys"],
        test_keys,
    )

    assert_disjoint(
        artifact["validation_keys"],
        test_keys,
    )

    require_holdout_labels(
        test,
        model.configuration_signature,
    )

    metrics = evaluate_calibrator(
        model,
        test,
        artifact["threshold"],
    )

    write_json(
        args.output,
        metrics,
    )

    print(
        json.dumps(metrics, indent=2)
    )

    print(f"\nTest results saved: {args.output}")


def ask(args):

    artifact = read_json(args.model)

    model = CalibrationModel.from_dict(
        artifact["model"]
    )

    settings = Settings.from_json(
        args.config
    )

    pipeline = CalibratedFairTrustRAG(
        settings=settings,
        calibration_model=model,
        maximum_error_probability=(
            artifact["threshold"]
        ),
    )

    if pipeline.ingest(args.documents) == 0:
        raise ValueError("No documents indexed")

    report = pipeline.ask(
        args.question
    )

    print(
        json.dumps(
            report.to_dict(),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


def main():

    parser = argparse.ArgumentParser(
        description="FairTrust-RAG risk calibration"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    collect_parser = commands.add_parser("collect")

    collect_parser.add_argument(
        "--documents",
        required=True,
    )

    collect_parser.add_argument(
        "--dataset",
        required=True,
    )

    collect_parser.add_argument(
        "--config",
        default="configs/default.json",
    )

    collect_parser.add_argument(
        "--output",
        required=True,
    )

    collect_parser.set_defaults(
        handler=collect
    )

    fit_parser = commands.add_parser("fit")

    fit_parser.add_argument(
        "--train",
        required=True,
    )

    fit_parser.add_argument(
        "--validation",
        required=True,
    )

    fit_parser.add_argument(
        "--threshold",
        type=float,
        default=0.20,
    )

    fit_parser.add_argument(
        "--output",
        required=True,
    )

    fit_parser.set_defaults(
        handler=fit
    )

    evaluate_parser = commands.add_parser(
        "evaluate"
    )

    evaluate_parser.add_argument(
        "--model",
        required=True,
    )

    evaluate_parser.add_argument(
        "--test",
        required=True,
    )

    evaluate_parser.add_argument(
        "--output",
        required=True,
    )

    evaluate_parser.set_defaults(
        handler=evaluate
    )

    ask_parser = commands.add_parser("ask")

    ask_parser.add_argument(
        "--model",
        required=True,
    )

    ask_parser.add_argument(
        "--documents",
        required=True,
    )

    ask_parser.add_argument(
        "--question",
        required=True,
    )

    ask_parser.add_argument(
        "--config",
        default="configs/default.json",
    )

    ask_parser.set_defaults(
        handler=ask
    )

    args = parser.parse_args()

    args.handler(args)


if __name__ == "__main__":
    main()
