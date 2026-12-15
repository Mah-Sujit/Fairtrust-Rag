
"""Experimental answer-error calibration."""

import hashlib
import json
import math

from dataclasses import asdict, dataclass
from typing import List, Mapping, Sequence


SCHEMA_VERSION = 1

FEATURE_NAMES = (
    "best_semantic_score",
    "mean_semantic_score",
    "minimum_claim_support",
    "mean_claim_support",
    "scaled_reranker_logit",
    "reranker_missing",
)


def configuration_signature(
    settings,
    atomic_enabled: bool,
) -> str:

    payload = {
        "schema_version": SCHEMA_VERSION,
        "settings": asdict(settings),
        "atomic_decomposition": atomic_enabled,
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def _number(value) -> bool:

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def feature_vector(
    features: Mapping,
) -> List[float]:
    """Convert uncertainty diagnostics to fixed features."""

    values = []

    for name in FEATURE_NAMES[:4]:

        value = features.get(name)

        if not _number(value) or not 0 <= value <= 1:
            raise ValueError(
                f"Missing or invalid feature: {name}"
            )

        values.append(float(value))

    logit = features.get("best_reranker_logit")

    if logit is None:
        values.extend([0.0, 1.0])
    else:

        if not _number(logit):
            raise ValueError("Invalid reranker logit")

        values.extend([
            math.tanh(logit / 5.0),
            0.0,
        ])

    return values


def sigmoid(value: float) -> float:

    if value >= 0:
        return 1.0 / (
            1.0 + math.exp(-value)
        )

    exponential = math.exp(value)

    return exponential / (
        1.0 + exponential
    )


def eligible(row: Mapping) -> bool:

    return (
        row.get("decision") == "answer"
        and row.get("retrieval_score_scope") == "standard"
    )


def labelled_samples(rows, signature):

    samples = []

    for row in rows:

        if row.get("configuration_signature") != signature:
            raise ValueError(
                "Calibration configuration mismatch"
            )

        if not eligible(row):
            continue

        label = row.get("error_label")

        if type(label) is not int or label not in (0, 1):
            raise ValueError(
                f"Missing independent label: {row['case_id']}"
            )

        samples.append((
            feature_vector(row["uncertainty"]),
            label,
        ))

    return samples


@dataclass(frozen=True)
class CalibrationModel:

    schema_version: int
    configuration_signature: str

    means: List[float]
    scales: List[float]
    weights: List[float]
    intercept: float

    training_samples: int

    def __post_init__(self):

        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                "Unsupported calibration schema"
            )

        size = len(FEATURE_NAMES)

        for vector in (
            self.means,
            self.scales,
            self.weights,
        ):

            if len(vector) != size:
                raise ValueError(
                    "Invalid calibration dimensions"
                )

            if not all(
                _number(value)
                for value in vector
            ):
                raise ValueError(
                    "Invalid calibration parameters"
                )

        if any(scale <= 0 for scale in self.scales):
            raise ValueError(
                "Calibration scales must be positive"
            )

        if not _number(self.intercept):
            raise ValueError(
                "Invalid intercept"
            )

    def predict_error(
        self,
        features: Mapping,
    ) -> float:

        vector = feature_vector(features)

        standardized = [
            (value - mean) / scale
            for value, mean, scale in zip(
                vector,
                self.means,
                self.scales,
            )
        ]

        logit = self.intercept + sum(
            weight * value
            for weight, value in zip(
                self.weights,
                standardized,
            )
        )

        if not math.isfinite(logit):
            raise ValueError(
                "Non-finite calibration prediction"
            )

        return sigmoid(logit)

    def to_dict(self):

        return asdict(self)

    @classmethod
    def from_dict(cls, payload):

        return cls(**payload)


def fit_calibrator(
    rows: Sequence[Mapping],
    signature: str,
    minimum_samples: int = 50,
    minimum_per_class: int = 10,
    iterations: int = 1500,
    learning_rate: float = 0.05,
    regularization: float = 0.01,
) -> CalibrationModel:

    if (
        minimum_samples < 2
        or minimum_per_class < 1
        or iterations < 1
        or not 0 < learning_rate <= 1
        or not 0 <= regularization <= 1
    ):
        raise ValueError(
            "Invalid calibration training parameters"
        )

    samples = labelled_samples(
        rows,
        signature,
    )

    if len(samples) < minimum_samples:

        raise ValueError(
            f"Need at least {minimum_samples} "
            f"eligible labelled answers; found {len(samples)}"
        )

    labels = [
        label for _, label in samples
    ]

    if (
        labels.count(0) < minimum_per_class
        or labels.count(1) < minimum_per_class
    ):
        raise ValueError(
            "Insufficient correct or incorrect examples"
        )

    n = len(samples)
    dimensions = len(FEATURE_NAMES)

    means = [
        sum(vector[j] for vector, _ in samples) / n
        for j in range(dimensions)
    ]

    scales = []

    for j in range(dimensions):

        variance = sum(
            (vector[j] - means[j]) ** 2
            for vector, _ in samples
        ) / n

        scale = math.sqrt(variance)

        scales.append(
            scale if scale > 1e-8 else 1.0
        )

    training = [
        (
            [
                (value - mean) / scale
                for value, mean, scale in zip(
                    vector,
                    means,
                    scales,
                )
            ],
            label,
        )
        for vector, label in samples
    ]

    weights = [0.0] * dimensions

    prevalence = sum(labels) / n

    intercept = math.log(
        prevalence / (1.0 - prevalence)
    )

    # Batch gradient descent.
    for _ in range(iterations):

        gradient = [0.0] * dimensions
        bias_gradient = 0.0

        for vector, label in training:

            prediction = sigmoid(
                intercept + sum(
                    weight * value
                    for weight, value in zip(
                        weights,
                        vector,
                    )
                )
            )

            error = prediction - label

            bias_gradient += error

            for j in range(dimensions):

                gradient[j] += (
                    error * vector[j]
                )

        for j in range(dimensions):

            weights[j] -= learning_rate * (
                gradient[j] / n
                + regularization * weights[j]
            )

        intercept -= (
            learning_rate * bias_gradient / n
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


def calibration_metrics(
    probabilities,
    labels,
    bins: int = 10,
):

    if len(probabilities) != len(labels):
        raise ValueError(
            "Prediction and label count mismatch"
        )

    if bins < 1:
        raise ValueError("Invalid bin count")

    if not probabilities:
        return {
            "samples": 0,
            "brier_score": None,
            "expected_calibration_error": None,
            "reliability_bins": [],
        }

    buckets = [[] for _ in range(bins)]

    for probability, label in zip(
        probabilities,
        labels,
    ):

        if (
            not _number(probability)
            or not 0 <= probability <= 1
            or type(label) is not int
            or label not in (0, 1)
        ):
            raise ValueError(
                "Invalid probability or label"
            )

        index = min(
            int(probability * bins),
            bins - 1,
        )

        buckets[index].append((
            probability,
            label,
        ))

    n = len(labels)

    brier = sum(
        (probability - label) ** 2
        for probability, label in zip(
            probabilities,
            labels,
        )
    ) / n

    ece = 0.0
    reliability = []

    for index, bucket in enumerate(buckets):

        if not bucket:
            continue

        count = len(bucket)

        mean_prediction = sum(
            p for p, _ in bucket
        ) / count

        observed_error = sum(
            label for _, label in bucket
        ) / count

        ece += (
            count / n
            * abs(
                mean_prediction - observed_error
            )
        )

        reliability.append({
            "lower_bound": index / bins,
            "upper_bound": (index + 1) / bins,
            "count": count,
            "predicted_error": mean_prediction,
            "observed_error": observed_error,
        })

    return {
        "samples": n,
        "brier_score": brier,
        "expected_calibration_error": ece,
        "reliability_bins": reliability,
    }


def evaluate_calibrator(
    model: CalibrationModel,
    rows,
    maximum_error_probability: float,
):

    if (
        not _number(maximum_error_probability)
        or not 0 <= maximum_error_probability <= 1
    ):
        raise ValueError(
            "Invalid error-probability threshold"
        )

    # Ensure all eligible answers are labelled.
    labelled_samples(
        rows,
        model.configuration_signature,
    )

    probabilities = []
    labels = []

    accepted_labels = []

    for row in rows:

        if not eligible(row):
            continue

        probability = model.predict_error(
            row["uncertainty"]
        )

        label = row["error_label"]

        probabilities.append(probability)
        labels.append(label)

        if probability <= maximum_error_probability:
            accepted_labels.append(label)

    total = len(rows)

    metrics = calibration_metrics(
        probabilities,
        labels,
    )

    metrics.update({
        "total_questions": total,

        "original_answer_coverage": (
            sum(
                row["decision"] == "answer"
                for row in rows
            ) / total
            if total else None
        ),

        "eligible_answer_count": len(labels),

        "eligible_baseline_error_rate": (
            sum(labels) / len(labels)
            if labels else None
        ),

        "calibrated_answer_coverage": (
            len(accepted_labels) / total
            if total else None
        ),

        "calibrated_selective_error_rate": (
            sum(accepted_labels)
            / len(accepted_labels)
            if accepted_labels else None
        ),

        "accepted_count": len(accepted_labels),

        "maximum_error_probability": (
            maximum_error_probability
        ),
    })

    return metrics
