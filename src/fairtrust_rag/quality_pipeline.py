
"""Experimental FairTrust-RAG answer-quality pipeline."""

from dataclasses import (
    asdict,
    dataclass,
    replace,
)
from typing import Optional

from .advanced_pipeline import (
    AdvancedFairTrustRAG,
    AdvancedTrustReport,
)
from .answer_quality import (
    AnswerAssessment,
    AnswerQualityEvaluator,
)
from .claims import (
    AtomicAnswerGenerator,
    AtomicClaimDecomposer,
)
from .contextual_conflicts import (
    ContextualConflictDetector,
)
from .contextual_verification import (
    ContextualEvidenceVerifier,
)
from .local_json import OllamaJSON
from .reasoning import BridgeAnswerGenerator
from .structured_reasoning import (
    FollowUpQueryPlanner,
    StructuredChainGenerator,
)


EXPERIMENT_MODES = (
    "contextual",
    "relevance",
    "complete",
    "structured",
    "multi_hop",
)


@dataclass(frozen=True)
class QualityTrustReport(AdvancedTrustReport):

    experiment_mode: str = "contextual"

    pre_quality_decision: Optional[str] = None

    original_retrieval_scope: Optional[str] = None

    answer_assessment: Optional[
        AnswerAssessment
    ] = None

    def to_dict(self):

        result = super().to_dict()

        result.update({
            "experiment_mode": self.experiment_mode,

            "pre_quality_decision": (
                self.pre_quality_decision
            ),

            "original_retrieval_scope": (
                self.original_retrieval_scope
            ),

            "answer_assessment": (
                asdict(self.answer_assessment)

                if self.answer_assessment is not None

                else None
            ),

            "experiment_only": True,
        })

        return result


def apply_quality_gate(
    report,
    assessment,
    require_complete=True,
):

    # Never overturn an earlier safety rejection.
    if report.decision != "answer":
        return report

    if (
        assessment is not None
        and assessment.passes(
            require_complete=require_complete
        )
    ):

        return report

    return replace(
        report,

        decision="abstain",

        answer=None,

        citations=[],

        risk_score=1.0,

        reason=(
            "The answer failed experimental "
            "question-answer quality verification."
        ),
    )


class QualityFairTrustRAG(AdvancedFairTrustRAG):

    """Experimental pipeline with configurable quality gates."""

    def __init__(
        self,
        settings,
        client=None,
        mode="complete",
    ):

        if settings.verification_provider != "nli":

            raise ValueError(
                "NLI verification is required"
            )

        if not settings.citation_verification_enabled:

            raise ValueError(
                "Citation verification is required"
            )

        if not settings.conflict_detection_enabled:

            raise ValueError(
                "Conflict detection is required"
            )

        super().__init__(
            settings=settings
        )

        self.client = client or OllamaJSON(
            model=settings.ollama_model,

            base_url=settings.ollama_url,

            timeout_seconds=(
                settings.ollama_timeout_seconds
            ),
        )

        self.quality_evaluator = (
            AnswerQualityEvaluator(
                self.client
            )
        )

        self.follow_up_planner = (
            FollowUpQueryPlanner(
                self.client,
                maximum_queries=2,
            )
        )

        original_verifier = self.verifier

        original_detector = self.conflict_detector

        self.original_generator = self.generator

        # Reuse the loaded NLI model.
        self.verifier = ContextualEvidenceVerifier(
            model_name=original_verifier.model_name,

            cross_encoder=original_verifier.model,

            minimum_confidence=(
                original_verifier.minimum_confidence
            ),
        )

        self.conflict_detector = (
            ContextualConflictDetector(
                cross_encoder=original_detector.model,

                minimum_confidence=(
                    original_detector.minimum_confidence
                ),

                minimum_lexical_overlap=(
                    original_detector.minimum_lexical_overlap
                ),

                max_pairs=original_detector.max_pairs,
            )
        )

        structured_generator = (
            StructuredChainGenerator(
                self.client
            )
        )

        # Keep the original atomic verification
        # configuration consistent across generators.
        if self.atomic_decomposition_enabled:

            structured_generator = (
                AtomicAnswerGenerator(
                    structured_generator,

                    AtomicClaimDecomposer(
                        verifier=original_verifier,

                        minimum_confidence=0.90,
                    ),
                )
            )

        # Retain the earlier bounded bridge reasoner
        # for questions matching its explicit patterns.
        self.structured_generator = (
            BridgeAnswerGenerator(
                generator=structured_generator,

                analyzer=self.query_analyzer,

                reasoner=self.reasoner,
            )
        )

        self.configure(mode)

    def configure(self, mode):

        if mode not in EXPERIMENT_MODES:

            raise ValueError(
                f"Unknown experiment mode: {mode}"
            )

        self.experiment_mode = mode

        if mode in ("structured", "multi_hop"):

            self.generator = (
                self.structured_generator
            )

        else:

            self.generator = (
                self.original_generator
            )

    def _retrieve(
        self,
        question,
        top_k,
        retry=False,
    ):

        initial = super()._retrieve(
            question,
            top_k,
            retry=retry,
        )

        if self.experiment_mode != "multi_hop":

            return initial

        if not initial:
            return initial

        analysis = self.query_analyzer.analyze(
            question
        )

        # Avoid duplicating the existing explicit
        # two-hop retrieval procedure.
        if analysis.requires_multi_hop:

            return initial

        queries = self.follow_up_planner.plan(
            question,
            initial,
        )

        merged = list(initial)

        for index, query in enumerate(queries, 1):

            retrieved = self._search_step(
                query,

                top_k,

                retry=False,

                stage=(
                    f"planned_follow_up_{index}"
                ),
            )

            merged = self._merge_evidence(
                merged,
                retrieved,
            )

        return merged

    def ask(self, question):

        report = super().ask(question)

        original_decision = report.decision

        original_scope = (
            report.retrieval_score_scope
        )

        assessment = None

        mode = self.experiment_mode

        if (
            mode != "contextual"
            and report.decision == "answer"
        ):

            assessment = (
                self.quality_evaluator.assess(
                    question=question,

                    answer=report.answer,

                    citations=report.citations,

                    evidence=report.retrieved,
                )
            )

            report = apply_quality_gate(
                report,

                assessment,

                require_complete=(
                    mode != "relevance"
                ),
            )

        # Keep experimental outputs separate from
        # the previous calibration feature distribution.
        report = replace(
            report,

            retrieval_score_scope=(
                "experimental_mixed_queries"

                if mode == "multi_hop"

                else "experimental_quality"
            ),
        )

        return QualityTrustReport(
            **vars(report),

            experiment_mode=mode,

            pre_quality_decision=original_decision,

            original_retrieval_scope=(
                original_scope
            ),

            answer_assessment=assessment,
        )
