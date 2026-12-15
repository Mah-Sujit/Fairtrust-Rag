
"""Research metrics and configuration-specific error calibration."""

import math

from collections import Counter

from .calibration import (
    CalibrationModel,
    SCHEMA_VERSION,
    calibration_metrics,
    feature_vector,
    sigmoid,
)
from .benchmark_converters import question_key
from .dataset_splitter import validate_splits


def divide(numerator, denominator):

    return (
        numerator / denominator
        if denominator
        else None
    )


def mean(values):

    values = [
        value for value in values
        if value is not None
    ]

    return divide(sum(values), len(values))


def summarize_results(rows):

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

    labelled = [
        row for row in accepted
        if (
            type(row.get("error_label")) is int
            and row["error_label"] in (0, 1)
            and row.get("label_source") == "human"
        )
    ]

    fully_labelled = len(labelled) == len(accepted)

    errors = sum(
        row["error_label"]
        for row in labelled
    )

    correct = len(labelled) - errors

    return {
        "questions": len(rows),

        "decisions": dict(Counter(
            row["decision"] for row in rows
        )),

        "answer_coverage": divide(
            len(accepted), len(rows)
        ),

        "answerable_coverage": divide(
            sum(
                row["decision"] == "answer"
                for row in answerable
            ),
            len(answerable),
        ),

        "unanswerable_abstention_rate": divide(
            sum(
                row["decision"] == "abstain"
                for row in unanswerable
            ),
            len(unanswerable),
        ),

        "answers_on_unanswerable": sum(
            row["decision"] == "answer"
            for row in unanswerable
        ),

        "answerable_exact_match": mean([
            row.get("exact_match")
            for row in answerable
        ]),

        "answerable_token_f1": mean([
            row.get("token_f1")
            for row in answerable
        ]),

        "supporting_document_recall": mean([
            row.get("supporting_document_recall")
            for row in rows
        ]),

        "complete_document_recall": mean([
            row.get("all_supporting_documents_found")
            for row in rows
        ]),

        "mrr": mean([
            row.get("retrieval_reciprocal_rank")
            for row in rows
        ]),

        "mean_inference_latency_ms": mean([
            row.get("inference_latency_ms")
            for row in rows
        ]),

        "human_labelled_answers": len(labelled),

        "all_accepted_answers_labelled": fully_labelled,

        "selective_error_rate": (
            divide(errors, len(accepted))
            if fully_labelled
            else None
        ),

        "correct_answer_coverage": (
            divide(correct, len(rows))
            if fully_labelled
            else None
        ),
    }


def validate_partitions(partitions):

    if any(not rows for rows in partitions.values()):
        raise ValueError("Empty research partition")

    validate_splits(partitions)

    signatures = {
        row["configuration_signature"]

        for rows in partitions.values()

        for row in rows
    }

    if len(signatures) != 1:

        raise ValueError(
            "Calibration cannot mix configurations"
        )

    for name, rows in partitions.items():

        for row in rows:

            if row["experimental_split"] != name:

                raise ValueError("Incorrect partition metadata")

            if row.get("annotation_total") != len(rows):

                raise ValueError(
                    "Annotation file is incomplete"
                )

    return next(iter(signatures))


def labelled_candidates(rows, signature):

    candidates = []

    for row in rows:

        if row["configuration_signature"] != signature:

            raise ValueError("Configuration signature mismatch")

        if row["decision"] != "answer":
            continue

        label = row.get("error_label")

        if (
            type(label) is not int
            or label not in (0, 1)
            or row.get("label_source") != "human"
            or not row.get("annotator")
        ):

            raise ValueError(
                f"Missing human label: {row['case_id']}"
            )

        vector = feature_vector(row["uncertainty"])

        candidates.append((row, vector, label))

    return candidates


def fit_research_calibrator(
    rows,
    signature,
    minimum_samples=50,
    minimum_per_class=10,
    iterations=1500,
    learning_rate=0.05,
    regularization=0.01,
):

    if (
        minimum_samples < 2
        or minimum_per_class < 1
        or iterations < 1
        or not 0 < learning_rate <= 1
        or not 0 <= regularization <= 1
    ):

        raise ValueError("Invalid training parameters")

    samples = labelled_candidates(rows, signature)

    labels = [
        label for _, _, label in samples
    ]

    n = len(samples)

    if n < minimum_samples:

        raise ValueError(
            f"Need {minimum_samples} labelled accepted "
            f"answers; found {n}"
        )

    if (
        labels.count(0) < minimum_per_class
        or labels.count(1) < minimum_per_class
    ):

        raise ValueError(
            "Insufficient correct or incorrect examples"
        )

    vectors = [
        vector for _, vector, _ in samples
    ]

    dimensions = len(vectors[0])

    means = [
        sum(vector[j] for vector in vectors) / n
        for j in range(dimensions)
    ]

    scales = []

    for j in range(dimensions):

        deviation = math.sqrt(
            sum(
                (vector[j] - means[j]) ** 2
                for vector in vectors
            ) / n
        )

        scales.append(
            deviation if deviation > 1e-8 else 1.0
        )

    standardized = [
        [
            (value - means[j]) / scales[j]
            for j, value in enumerate(vector)
        ]
        for vector in vectors
    ]

    weights = [0.0] * dimensions

    prevalence = sum(labels) / n

    intercept = math.log(
        prevalence / (1 - prevalence)
    )

    for _ in range(iterations):

        gradients = [0.0] * dimensions

        intercept_gradient = 0.0

        for vector, label in zip(standardized, labels):

            probability = sigmoid(
                intercept + sum(
                    weight * value

                    for weight, value in zip(
                        weights,
                        vector,
                    )
                )
            )

            error = probability - label

            intercept_gradient += error

            for j in range(dimensions):

                gradients[j] += error * vector[j]

        for j in range(dimensions):

            weights[j] -= learning_rate * (
                gradients[j] / n
                + regularization * weights[j]
            )

        intercept -= (
            learning_rate * intercept_gradient / n
        )

    return CalibrationModel(
        schema_version=SCHEMA_VERSION,
        configuration_signature=signature,
        means=means,
        scales=scales,
        weights=weights,
        intercept=intercept,
        training_samples=n,
    )


def predict_candidates(model, rows):

    samples = labelled_candidates(
        rows,
        model.configuration_signature,
    )

    return [
        {
            "case_id": row["case_id"],

            "probability": model.predict_error(
                row["uncertainty"]
            ),

            "label": label,
        }

        for row, _, label in samples
    ]


def validate_predictions(predictions, total_questions):

    if (
        type(total_questions) is not int
        or total_questions < len(predictions)
    ):

        raise ValueError("Invalid question count")

    for item in predictions:

        probability = item["probability"]

        label = item["label"]

        if (
            isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
            or type(label) is not int
            or label not in (0, 1)
        ):

            raise ValueError("Invalid probability or label")


def risk_coverage_curve(predictions, total_questions):
    """Tie-grouped empirical risk–coverage curve."""

    validate_predictions(predictions, total_questions)

    ordered = sorted(
        predictions,
        key=lambda row: row["probability"],
    )

    points = [{
        "threshold": None,
        "accepted_count": 0,
        "coverage": 0.0,
        "candidate_coverage": 0.0,
        "selective_error": None,
        "correct_answer_coverage": 0.0,
    }]

    accepted = 0

    errors = 0

    index = 0

    aurc = 0.0

    while index < len(ordered):

        threshold = ordered[index]["probability"]

        before = accepted

        while (
            index < len(ordered)
            and ordered[index]["probability"] == threshold
        ):

            accepted += 1

            errors += ordered[index]["label"]

            index += 1

        risk = errors / accepted

        # Right-endpoint integration across complete
        # groups of tied confidence predictions.
        aurc += (
            (accepted - before) / len(ordered)
        ) * risk

        points.append({
            "threshold": threshold,

            "accepted_count": accepted,

            "coverage": divide(
                accepted,
                total_questions,
            ),

            "candidate_coverage": divide(
                accepted,
                len(ordered),
            ),

            "selective_error": risk,

            "correct_answer_coverage": divide(
                accepted - errors,
                total_questions,
            ),
        })

    return {
        "points": points,

        "candidate_aurc": (
            aurc if ordered else None
        ),

        "maximum_available_coverage": divide(
            len(ordered),
            total_questions,
        ),
    }


def choose_threshold(
    predictions,
    total_questions,
    target_error=0.10,
    minimum_accepted=10,
):

    if not 0 <= target_error <= 1:

        raise ValueError("Invalid target error")

    if minimum_accepted < 1:

        raise ValueError("Invalid minimum accepted count")

    curve = risk_coverage_curve(
        predictions,
        total_questions,
    )

    eligible = [
        point for point in curve["points"]

        if (
            point["accepted_count"] >= minimum_accepted
            and point["selective_error"] is not None
            and point["selective_error"] <= target_error
        )
    ]

    if not eligible:

        return None

    return max(
        eligible,
        key=lambda point: point["accepted_count"],
    )


def apply_research_calibration(model, row, threshold):

    if (
        row["configuration_signature"]
        != model.configuration_signature
    ):

        raise ValueError("Calibration configuration mismatch")

    if threshold is not None and (
        not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):

        raise ValueError("Invalid threshold")

    decision = row["decision"]

    probability = None

    calibrated_decision = decision

    if decision == "answer":

        probability = model.predict_error(
            row["uncertainty"]
        )

        if threshold is None or probability > threshold:

            calibrated_decision = "abstain"

    return {
        **row,

        "original_decision": decision,

        "calibrated_decision": calibrated_decision,

        "estimated_error_probability": probability,

        "calibrated_answer": (
            row["answer"]
            if calibrated_decision == "answer"
            else None
        ),

        "calibrated_citations": (
            row.get("citations", [])
            if calibrated_decision == "answer"
            else []
        ),
    }


def evaluate_research_calibrator(
    model,
    rows,
    threshold,
):

    predictions = predict_candidates(
        model,
        rows,
    )

    accepted = [
        item for item in predictions

        if (
            threshold is not None
            and item["probability"] <= threshold
        )
    ]

    errors = sum(
        item["label"] for item in accepted
    )

    probabilities = [
        item["probability"] for item in predictions
    ]

    labels = [
        item["label"] for item in predictions
    ]

    return {

        **calibration_metrics(
            probabilities,
            labels,
        ),

        "total_questions": len(rows),

        "original_coverage": divide(
            len(predictions),
            len(rows),
        ),

        "calibrated_coverage": divide(
            len(accepted),
            len(rows),
        ),

        "selective_error_rate": divide(
            errors,
            len(accepted),
        ),

        "correct_answer_coverage": divide(
            len(accepted) - errors,
            len(rows),
        ),

        "threshold": threshold,

        "accepted_count": len(accepted),

        "risk_coverage": risk_coverage_curve(
            predictions,
            len(rows),
        ),
    }
