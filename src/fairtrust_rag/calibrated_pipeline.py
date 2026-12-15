
"""Experimental calibrated selective-answering controller."""

import math

from dataclasses import asdict, dataclass
from typing import Optional

from .advanced_pipeline import (
    AdvancedFairTrustRAG,
    AdvancedTrustReport,
)
from .calibration import (
    CalibrationModel,
    configuration_signature,
)
from .config import Settings


@dataclass(frozen=True)
class CalibratedTrustReport(AdvancedTrustReport):

    original_decision: Optional[str] = None

    estimated_error_probability: Optional[float] = None

    calibration_status: str = "not_evaluated"

    calibration_threshold: Optional[float] = None

    def to_dict(self):

        output = super().to_dict()

        output.update({
            "original_decision": self.original_decision,

            "estimated_error_probability": (
                self.estimated_error_probability
            ),

            "calibration_status": (
                self.calibration_status
            ),

            "calibration_threshold": (
                self.calibration_threshold
            ),
        })

        return output


def apply_calibration(
    report: AdvancedTrustReport,
    model: CalibrationModel,
    maximum_error_probability: float,
) -> CalibratedTrustReport:
    """Add an error-probability gate without weakening safety."""

    if (
        isinstance(maximum_error_probability, bool)
        or not math.isfinite(maximum_error_probability)
        or not 0 <= maximum_error_probability <= 1
    ):
        raise ValueError(
            "Invalid calibration threshold"
        )

    result = dict(vars(report))

    result.update({
        "original_decision": report.decision,

        "estimated_error_probability": None,

        "calibration_status": "not_evaluated",

        "calibration_threshold": (
            maximum_error_probability
        ),
    })

    # Existing safety decisions always take priority.
    if report.decision != "answer":

        result["calibration_status"] = (
            "blocked_by_original_pipeline"
        )

        return CalibratedTrustReport(**result)

    # Do not apply a single-hop calibration model
    # to multi-hop retrieval features.
    if report.retrieval_score_scope != "standard":

        result.update({
            "decision": "abstain",
            "answer": None,
            "citations": [],
            "reason": (
                "No calibration model is available "
                "for this reasoning scope."
            ),
            "calibration_status": "unsupported_scope",
        })

        return CalibratedTrustReport(**result)

    try:

        if report.uncertainty is None:
            raise ValueError(
                "Uncertainty features unavailable"
            )

        probability = model.predict_error(
            asdict(report.uncertainty)
        )

    except (TypeError, ValueError, OverflowError):

        result.update({
            "decision": "abstain",
            "answer": None,
            "citations": [],
            "reason": (
                "Calibration features are missing "
                "or invalid."
            ),
            "calibration_status": "invalid_features",
        })

        return CalibratedTrustReport(**result)

    if (
        not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError(
            "Calibration model returned invalid probability"
        )

    result["estimated_error_probability"] = (
        probability
    )

    if probability > maximum_error_probability:

        result.update({
            "decision": "abstain",
            "answer": None,
            "citations": [],
            "reason": (
                "Estimated error probability exceeds "
                "the configured calibration threshold."
            ),
            "calibration_status": "rejected",
        })

    else:

        result["calibration_status"] = "accepted"

    return CalibratedTrustReport(**result)


class CalibratedFairTrustRAG(AdvancedFairTrustRAG):

    def __init__(
        self,
        settings: Settings,
        calibration_model: CalibrationModel,
        maximum_error_probability: float = 0.20,
        enable_atomic_decomposition: bool = True,
    ) -> None:

        if settings.verification_provider != "nli":
            raise ValueError(
                "Calibration requires NLI verification"
            )

        if not settings.citation_verification_enabled:
            raise ValueError(
                "Calibration requires citation verification"
            )

        atomic_enabled = (
            enable_atomic_decomposition
            and settings.verification_provider == "nli"
        )

        signature = configuration_signature(
            settings,
            atomic_enabled,
        )

        if (
            signature
            != calibration_model.configuration_signature
        ):
            raise ValueError(
                "Calibration model was trained using "
                "a different pipeline configuration"
            )

        if (
            isinstance(maximum_error_probability, bool)
            or not math.isfinite(maximum_error_probability)
            or not 0 <= maximum_error_probability <= 1
        ):
            raise ValueError(
                "Invalid calibration threshold"
            )

        super().__init__(
            settings=settings,
            enable_atomic_decomposition=(
                enable_atomic_decomposition
            ),
        )

        self.calibration_model = calibration_model

        self.maximum_error_probability = (
            maximum_error_probability
        )

    def ask(
        self,
        question: str,
    ) -> CalibratedTrustReport:

        report = super().ask(question)

        return apply_calibration(
            report,
            self.calibration_model,
            self.maximum_error_probability,
        )
