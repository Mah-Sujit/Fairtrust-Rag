
"""Human annotation, research calibration and risk–coverage analysis."""

import argparse
import hashlib
import json

from pathlib import Path

from fairtrust_rag.benchmark_converters import (
    question_key,
    read_jsonl,
)
from fairtrust_rag.calibration import CalibrationModel
from fairtrust_rag.research_metrics import (
    apply_research_calibration,
    choose_threshold,
    evaluate_research_calibrator,
    fit_research_calibrator,
    labelled_candidates,
    predict_candidates,
    summarize_results,
    validate_partitions,
)


ARTIFACT_SCHEMA = "fairtrust_research_calibration_v1"


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def write_json(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("x", encoding="utf-8") as handle:

        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def keys_for_rows(rows):

    keys = set()

    for row in rows:

        keys.add(
            "id:" + row["case_id"]
        )

        keys.add(
            "question:" + question_key(
                row["question"]
            )
        )

        keys.update(
            "group:" + key
            for key in row["split_group_keys"]
        )

    return keys


def annotation_identity(row):

    ignored = {
        "error_label",
        "label_source",
        "annotator",
        "annotation_notes",
    }

    return {
        key: value

        for key, value in row.items()

        if key not in ignored
    }


def annotate(args):

    input_path = Path(args.input)

    data = read_json(input_path)

    rows = data["results"].get(args.variant)

    if not rows:

        raise ValueError("Selected variant has no results")

    run_hash = hashlib.sha256(
        input_path.read_bytes()
    ).hexdigest()

    records = [
        {
            **row,

            "annotation_total": len(rows),

            "annotation_run_sha256": run_hash,
        }

        for row in rows
    ]

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing = (
        read_jsonl(output)
        if output.exists()
        else []
    )

    if len(existing) > len(records):

        raise ValueError("Invalid annotation file length")

    for previous, expected in zip(existing, records):

        if (
            annotation_identity(previous)
            != annotation_identity(expected)
        ):

            raise ValueError(
                "Existing annotations do not match this run"
            )

        if (
            previous["decision"] == "answer"
            and previous.get("annotator") != args.annotator
        ):

            raise ValueError(
                "Resume with the original annotator identity"
            )

    with output.open("a", encoding="utf-8") as handle:

        for index in range(len(existing), len(records)):

            row = dict(records[index])

            row.update({
                "error_label": None,

                "label_source": None,

                "annotator": None,

                "annotation_notes": "",
            })

            if row["decision"] == "answer":

                print("\n" + "=" * 70)

                print(
                    f"Case {index + 1}/{len(records)}"
                )

                print("\nQUESTION:", row["question"])

                print("\nANSWER:", row["answer"])

                print(
                    "\nREFERENCE:",
                    row["reference_answers"],
                )

                cited = set(
                    row.get("citations", [])
                )

                print("\nCITED EVIDENCE")

                for item in row.get("retrieved", []):

                    if item["chunk_id"] in cited:

                        print(
                            item["source"],
                            item["text"],
                        )

                print("\nSOURCE CONTEXTS")

                for context in row.get("contexts", []):

                    print(
                        context["title"],
                        context["text"],
                    )

                # Do not display the model's quality
                # prediction or confidence score.
                while True:

                    label = input(
                        "\n0 = correct and complete, "
                        "1 = wrong or incomplete, "
                        "q = stop: "
                    ).strip().lower()

                    if label in {"0", "1", "q"}:
                        break

                if label == "q":

                    print("Partial annotations saved.")

                    return

                row["error_label"] = int(label)

                row["label_source"] = "human"

                row["annotator"] = args.annotator

                row["annotation_notes"] = input(
                    "Optional review notes: "
                ).strip()

            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )

            handle.flush()

    completed = read_jsonl(output)

    print("\nANNOTATION SUMMARY")

    print(json.dumps(
        summarize_results(completed),
        indent=2,
    ))


def fit(args):

    train = read_jsonl(args.train)

    validation = read_jsonl(args.validation)

    signature = validate_partitions({
        "train": train,
        "validation": validation,
    })

    validation_candidates = labelled_candidates(
        validation,
        signature,
    )

    validation_labels = [
        label
        for _, _, label in validation_candidates
    ]

    if (
        len(validation_labels) < 30
        or validation_labels.count(0) < 5
        or validation_labels.count(1) < 5
    ):

        raise ValueError(
            "Validation needs at least 30 labelled accepted "
            "answers, including five correct and five incorrect."
        )

    model = fit_research_calibrator(
        train,
        signature=signature,
        minimum_samples=50,
        minimum_per_class=10,
    )

    predictions = predict_candidates(
        model,
        validation,
    )

    selected = choose_threshold(
        predictions,
        total_questions=len(validation),
        target_error=args.target_error,
        minimum_accepted=args.minimum_accepted,
    )

    threshold = (
        selected["threshold"]
        if selected is not None
        else None
    )

    metrics = evaluate_research_calibrator(
        model,
        validation,
        threshold,
    )

    artifact = {
        "artifact_schema": ARTIFACT_SCHEMA,

        "experiment_only": True,

        "configuration_signature": signature,

        "model": model.to_dict(),

        "target_validation_error": args.target_error,

        "minimum_accepted": args.minimum_accepted,

        "selected_threshold": threshold,

        "threshold_selection": selected,

        "training_keys": sorted(
            keys_for_rows(train)
        ),

        "validation_keys": sorted(
            keys_for_rows(validation)
        ),

        "training_summary": summarize_results(train),

        "validation_metrics": metrics,
    }

    write_json(args.output, artifact)

    print(json.dumps(metrics, indent=2))

    if threshold is None:

        print(
            "No eligible validation threshold met "
            "the requested empirical error target."
        )

    print(f"Saved to: {args.output}")


def evaluate(args):

    artifact = read_json(args.model)

    if artifact.get("artifact_schema") != ARTIFACT_SCHEMA:

        raise ValueError(
            "Not a research calibration artifact"
        )

    rows = read_jsonl(args.test)

    signature = validate_partitions({
        "test": rows
    })

    if signature != artifact["configuration_signature"]:

        raise ValueError(
            "Test configuration differs from fitted model"
        )

    previous_keys = (
        set(artifact["training_keys"])
        | set(artifact["validation_keys"])
    )

    if keys_for_rows(rows) & previous_keys:

        raise ValueError(
            "Training/validation/test leakage detected"
        )

    model = CalibrationModel.from_dict(
        artifact["model"]
    )

    threshold = artifact["selected_threshold"]

    metrics = evaluate_research_calibrator(
        model,
        rows,
        threshold,
    )

    results = [
        apply_research_calibration(
            model,
            row,
            threshold,
        )
        for row in rows
    ]

    write_json(
        args.output,
        {
            "experiment": "calibrated_independent_test",

            "configuration_signature": signature,

            "calibration_model": args.model,

            "selected_threshold": threshold,

            "metrics": metrics,

            "results": results,
        },
    )

    print(json.dumps(metrics, indent=2))


def compare(args):

    comparison = {}

    paired_cases = None

    partition = None

    for filename in args.inputs:

        rows = read_jsonl(filename)

        if not rows:

            raise ValueError(
                f"Empty annotation file: {filename}"
            )

        split = rows[0]["experimental_split"]

        signature = validate_partitions({
            split: rows
        })

        labelled_candidates(
            rows,
            signature,
        )

        variant = rows[0]["research_variant"]

        if variant in comparison:

            raise ValueError(
                f"Duplicate comparison variant: {variant}"
            )

        case_identity = sorted(
            (
                row["case_id"],
                row["question"],
                row["expected_decision"],
                tuple(row["reference_answers"]),
            )
            for row in rows
        )

        if paired_cases is None:

            paired_cases = case_identity

            partition = split

        elif (
            case_identity != paired_cases
            or split != partition
        ):

            raise ValueError(
                "Ablations must use identical questions "
                "and the same partition"
            )

        comparison[variant] = {
            "configuration_signature": signature,
            **summarize_results(rows),
        }

    write_json(
        args.output,
        {
            "experiment": "human_labelled_ablation_comparison",

            "experimental_split": partition,

            "comparison": comparison,
        },
    )

    print(json.dumps(comparison, indent=2))


def plot(args):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    data = read_json(args.input)

    metrics = data.get(
        "metrics",
        data.get("validation_metrics"),
    )

    if metrics is None:

        raise ValueError("No calibration metrics found")

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    points = [
        point
        for point in metrics["risk_coverage"]["points"]

        if point["selective_error"] is not None
    ]

    if points:

        figure, axis = plt.subplots()

        axis.plot(
            [
                point["coverage"]
                for point in points
            ],
            [
                point["selective_error"]
                for point in points
            ],
            marker="o",
            markersize=3,
        )

        axis.set(
            xlabel="Coverage across all questions",
            ylabel="Selective error rate",
            title="FairTrust-RAG risk–coverage curve",
            xlim=(0, 1),
            ylim=(0, 1),
        )

        axis.grid(alpha=0.25)

        figure.tight_layout()

        figure.savefig(
            output / "risk_coverage.png",
            dpi=200,
        )

        plt.close(figure)

    bins = metrics["reliability_bins"]

    if bins:

        figure, axis = plt.subplots()

        axis.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Perfect calibration",
        )

        axis.scatter(
            [
                row["predicted_error"]
                for row in bins
            ],

            [
                row["observed_error"]
                for row in bins
            ],

            s=[
                20 + 3 * row["count"]
                for row in bins
            ],

            label="Observed bins",
        )

        axis.set(
            xlabel="Estimated error probability",
            ylabel="Observed answer error rate",
            title="FairTrust-RAG reliability diagram",
            xlim=(0, 1),
            ylim=(0, 1),
        )

        axis.grid(alpha=0.25)

        axis.legend()

        figure.tight_layout()

        figure.savefig(
            output / "reliability_diagram.png",
            dpi=200,
        )

        plt.close(figure)

    if not points and not bins:

        print("No accepted candidates available to plot.")

    else:

        print(f"Figures saved in: {output}")


def main():

    parser = argparse.ArgumentParser(
        description="FairTrust-RAG calibration research"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    annotation = commands.add_parser("annotate")

    annotation.add_argument("--input", required=True)

    annotation.add_argument("--variant", default="full")

    annotation.add_argument("--annotator", required=True)

    annotation.add_argument("--output", required=True)

    training = commands.add_parser("fit")

    training.add_argument("--train", required=True)

    training.add_argument("--validation", required=True)

    training.add_argument("--target-error", type=float, default=0.10)

    training.add_argument("--minimum-accepted", type=int, default=10)

    training.add_argument("--output", required=True)

    testing = commands.add_parser("evaluate")

    testing.add_argument("--model", required=True)

    testing.add_argument("--test", required=True)

    testing.add_argument("--output", required=True)

    comparison = commands.add_parser("compare")

    comparison.add_argument(
        "--inputs",
        nargs="+",
        required=True,
    )

    comparison.add_argument("--output", required=True)

    plotting = commands.add_parser("plot")

    plotting.add_argument("--input", required=True)

    plotting.add_argument("--output", required=True)

    args = parser.parse_args()

    actions = {
        "annotate": annotate,
        "fit": fit,
        "evaluate": evaluate,
        "compare": compare,
        "plot": plot,
    }

    actions[args.command](args)


if __name__ == "__main__":

    main()
