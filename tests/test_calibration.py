
"""Regression tests for statistical risk calibration."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from fairtrust_rag.advanced_pipeline import (
    AdvancedTrustReport,
)
from fairtrust_rag.calibrated_pipeline import (
    apply_calibration,
)
from fairtrust_rag.calibration import (
    CalibrationModel,
    calibration_metrics,
    configuration_signature,
    evaluate_calibrator,
    feature_vector,
    fit_calibrator,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.uncertainty import (
    UncertaintyFeatures,
)


SIGNATURE = "test_configuration"


def make_features(score):

    return {
        "best_semantic_score": score,
        "mean_semantic_score": score,
        "minimum_claim_support": score,
        "mean_claim_support": score,
        "best_reranker_logit": None,
    }


def make_rows():

    rows = []

    for index in range(60):

        error = index % 2

        score = (
            0.30 if error else 0.90
        )

        rows.append({
            "case_id": f"case_{index}",
            "question": f"Question {index}",
            "decision": "answer",
            "retrieval_score_scope": "standard",
            "configuration_signature": SIGNATURE,
            "uncertainty": make_features(score),
            "error_label": error,
        })

    return rows


@pytest.fixture(scope="module")
def trained_model():

    return fit_calibrator(
        make_rows(),
        SIGNATURE,
    )


def make_report():

    return AdvancedTrustReport(
        question="What is Python?",
        decision="answer",
        answer="Python is a programming language.",
        risk_score=0.0,
        reason="Original checks passed.",
        citations=["python"],
        retrieved=[],
        claims=[],
        conflicts=[],
        conflict_score=0.0,
        uncertainty=UncertaintyFeatures(
            best_semantic_score=0.90,
            mean_semantic_score=0.85,
            minimum_claim_support=0.95,
            mean_claim_support=0.95,
        ),
    )


def test_feature_vector():

    features = feature_vector(
        make_features(0.8)
    )

    assert len(features) == 6

    assert features[-2:] == [
        0.0,
        1.0,
    ]


@pytest.mark.parametrize(
    "score",
    [
        None,
        float("nan"),
        -0.1,
        1.1,
    ],
)
def test_invalid_features(score):

    with pytest.raises(ValueError):

        feature_vector(
            make_features(score)
        )


def test_calibrator_learns_direction(
    trained_model,
):

    reliable = trained_model.predict_error(
        make_features(0.90)
    )

    unreliable = trained_model.predict_error(
        make_features(0.30)
    )

    assert reliable < unreliable

    assert 0 <= reliable <= 1
    assert 0 <= unreliable <= 1


def test_small_training_set_rejected():

    with pytest.raises(ValueError):

        fit_calibrator(
            make_rows()[:5],
            SIGNATURE,
        )


def test_single_class_rejected():

    rows = make_rows()

    for row in rows:
        row["error_label"] = 0

    with pytest.raises(ValueError):

        fit_calibrator(
            rows,
            SIGNATURE,
        )


def test_unlabelled_answers_rejected():

    rows = make_rows()

    rows[0]["error_label"] = None

    with pytest.raises(ValueError):

        fit_calibrator(
            rows,
            SIGNATURE,
        )


def test_configuration_mismatch():

    rows = make_rows()

    rows[0][
        "configuration_signature"
    ] = "different"

    with pytest.raises(ValueError):

        fit_calibrator(
            rows,
            SIGNATURE,
        )


def test_model_serialization(trained_model):

    restored = CalibrationModel.from_dict(
        trained_model.to_dict()
    )

    features = make_features(0.75)

    assert restored.predict_error(
        features
    ) == pytest.approx(
        trained_model.predict_error(features)
    )


def test_brier_score():

    metrics = calibration_metrics(
        [0.10, 0.90],
        [0, 1],
    )

    assert metrics[
        "brier_score"
    ] == pytest.approx(0.01)


def test_expected_calibration_error():

    metrics = calibration_metrics(
        [0.10, 0.90],
        [0, 1],
    )

    assert metrics[
        "expected_calibration_error"
    ] == pytest.approx(0.10)


def test_empty_calibration_metrics():

    result = calibration_metrics(
        [],
        [],
    )

    assert result[
        "brier_score"
    ] is None

    assert result[
        "expected_calibration_error"
    ] is None


def test_calibration_accepts_low_error():

    model = Mock()

    model.predict_error.return_value = 0.05

    result = apply_calibration(
        make_report(),
        model,
        0.20,
    )

    assert result.decision == "answer"

    assert result.calibration_status == "accepted"

    assert result.estimated_error_probability == 0.05


def test_calibration_rejects_high_error():

    model = Mock()

    model.predict_error.return_value = 0.85

    result = apply_calibration(
        make_report(),
        model,
        0.20,
    )

    assert result.decision == "abstain"

    assert result.answer is None
    assert result.citations == []

    assert result.original_decision == "answer"

    assert result.calibration_status == "rejected"


@pytest.mark.parametrize(
    "decision",
    [
        "abstain",
        "show_conflict",
    ],
)
def test_original_safety_decisions_preserved(
    decision,
):

    model = Mock()

    original = replace(
        make_report(),
        decision=decision,
        answer=None,
        citations=[],
    )

    result = apply_calibration(
        original,
        model,
        0.20,
    )

    assert result.decision == decision

    model.predict_error.assert_not_called()


def test_multi_hop_scope_rejected():

    model = Mock()

    report = replace(
        make_report(),
        retrieval_score_scope=(
            "hop_query_or_expanded_query"
        ),
    )

    result = apply_calibration(
        report,
        model,
        0.20,
    )

    assert result.decision == "abstain"

    assert result.calibration_status == (
        "unsupported_scope"
    )

    model.predict_error.assert_not_called()


def test_missing_uncertainty_rejected():

    model = Mock()

    report = replace(
        make_report(),
        uncertainty=None,
    )

    result = apply_calibration(
        report,
        model,
        0.20,
    )

    assert result.decision == "abstain"

    assert result.calibration_status == (
        "invalid_features"
    )


def test_configuration_signature_changes():

    original = Settings()

    modified = replace(
        original,
        top_k=5,
    )

    assert configuration_signature(
        original,
        False,
    ) != configuration_signature(
        modified,
        False,
    )


def test_calibration_coverage_accounting(
    trained_model,
):

    rows = make_rows()

    rows.append({
        "case_id": "abstained",
        "decision": "abstain",
        "configuration_signature": SIGNATURE,
    })

    result = evaluate_calibrator(
        trained_model,
        rows,
        maximum_error_probability=0.20,
    )

    assert result["total_questions"] == 61

    assert result["eligible_answer_count"] == 60

    assert result[
        "original_answer_coverage"
    ] == pytest.approx(60 / 61)

    assert result[
        "calibrated_answer_coverage"
    ] <= result["original_answer_coverage"]
