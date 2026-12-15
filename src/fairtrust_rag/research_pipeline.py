
"""Configurable experimental FairTrust-RAG research pipeline."""

from dataclasses import dataclass, replace, asdict
from typing import Optional

from .claims import (
    AtomicAnswerGenerator,
    AtomicClaimDecomposer,
)
from .conflicts import NLIConflictDetector
from .evidence_anchored import EvidenceAnchoredGenerator
from .generation import AnswerGenerator
from .local_json import OllamaJSON
from .quality_pipeline import (
    QualityFairTrustRAG,
    QualityTrustReport,
)
from .reasoning import BridgeAnswerGenerator
from .research_verification import (
    WindowNLIVerifier,
    IndependentQualityEvaluator,
)
from .verification import NLIEvidenceVerifier


VARIANTS = (
    "full",
    "previous_pipeline",
    "without_context_nli",
    "without_independent_checks",
    "without_anchoring",
    "without_planned_hops",
    "character_chunks",
    "semantic_only",
    "without_reranker",
    "original_conflict_detector",
    "original_claim_verifier",
)


class RecordingAnswerGenerator(AnswerGenerator):

    def __init__(self, generator):

        self.generator = generator

        self.candidate = None

    def generate(self, question, evidence):

        result = self.generator.generate(
            question,
            evidence,
        )

        self.candidate = asdict(result)

        return result


@dataclass(frozen=True)
class ResearchTrustReport(QualityTrustReport):

    research_variant: str = "full"

    independent_checks: Optional[dict] = None

    direct_answer_proposal: Optional[str] = None

    generation_candidate: Optional[dict] = None

    contextual_nli_events: Optional[list] = None

    def to_dict(self):

        result = super().to_dict()

        result.update({
            "research_variant": self.research_variant,
            "independent_checks": self.independent_checks,
            "direct_answer_proposal": self.direct_answer_proposal,
            "generation_candidate": self.generation_candidate,
            "contextual_nli_events": self.contextual_nli_events,
            "calibration_applied": False,
            "experiment_only": True,
        })

        return result


class ResearchFairTrustRAG(QualityFairTrustRAG):

    """Research configurations; not a production safety guarantee."""

    def __init__(
        self,
        settings,
        variant="full",
        judge_model="llama3.2:3b",
        primary_client=None,
        judge_client=None,
    ):

        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")

        if judge_model == settings.ollama_model:
            raise ValueError(
                "Use different generation and judge models"
            )

        if settings.generation_provider != "extractive":
            raise ValueError(
                "Use the existing extractive baseline configuration"
            )

        if variant == "semantic_only":

            settings = replace(
                settings,
                retrieval_mode="semantic",
            )

        if variant == "without_reranker":

            settings = replace(
                settings,
                reranking_enabled=False,
            )

        mode = (
            "structured"
            if variant == "without_planned_hops"
            else "multi_hop"
        )

        super().__init__(
            settings=settings,
            client=primary_client,
            mode=mode,
        )

        self.variant = variant

        self.judge_model = judge_model

        self.judge_client = judge_client or OllamaJSON(
            model=judge_model,
            base_url=settings.ollama_url,
            timeout_seconds=settings.ollama_timeout_seconds,
        )

        self.independent_evaluator = (
            IndependentQualityEvaluator(self.judge_client)
        )

        original_model = self.verifier.model

        self.anchored_generator = None

        use_anchoring = variant not in {
            "without_anchoring",
            "previous_pipeline",
        }

        use_context_nli = variant not in {
            "without_context_nli",
            "original_claim_verifier",
            "previous_pipeline",
        }

        self.use_independent_checks = variant not in {
            "without_independent_checks",
            "previous_pipeline",
        }

        if variant == "original_claim_verifier":

            self.verifier = NLIEvidenceVerifier(
                model_name=settings.verification_model,
                minimum_confidence=settings.minimum_nli_confidence,
                cross_encoder=original_model,
            )

        elif use_context_nli:

            self.verifier = WindowNLIVerifier(
                scope_client=self.judge_client,
                model_name=settings.verification_model,
                minimum_confidence=settings.minimum_nli_confidence,
                cross_encoder=original_model,
            )

        if variant == "original_conflict_detector":

            self.conflict_detector = NLIConflictDetector(
                model_name=settings.verification_model,
                minimum_confidence=(
                    settings.minimum_conflict_confidence
                ),
                minimum_lexical_overlap=(
                    settings.minimum_conflict_overlap
                ),
                max_pairs=settings.maximum_conflict_pairs,
                cross_encoder=original_model,
            )

        if use_anchoring:

            self.anchored_generator = EvidenceAnchoredGenerator(
                self.client
            )

            generator = self.anchored_generator

            if self.atomic_decomposition_enabled:

                # Preserve the earlier atomic decomposition
                # configuration across experimental variants.
                decomposer = AtomicClaimDecomposer(
                    verifier=NLIEvidenceVerifier(
                        model_name=settings.verification_model,
                        minimum_confidence=(
                            settings.minimum_nli_confidence
                        ),
                        cross_encoder=original_model,
                    ),
                    minimum_confidence=0.90,
                )

                generator = AtomicAnswerGenerator(
                    generator,
                    decomposer,
                )

            self.generator = BridgeAnswerGenerator(
                generator=generator,
                analyzer=self.query_analyzer,
                reasoner=self.reasoner,
            )

        self.recorder = RecordingAnswerGenerator(
            self.generator
        )

        self.generator = self.recorder

    def ask(self, question):

        self.recorder.candidate = None

        if self.anchored_generator is not None:

            self.anchored_generator.last_direct_answer = None

            self.anchored_generator.last_outcome = None

        if isinstance(self.verifier, WindowNLIVerifier):

            self.verifier.events.clear()

        report = super().ask(question)

        direct_answer = (
            self.anchored_generator.last_direct_answer

            if self.anchored_generator is not None

            else None
        )

        independent = None

        if (
            report.decision == "answer"
            and self.use_independent_checks
        ):

            checks = self.independent_evaluator.evaluate(
                question=question,
                answer=report.answer,
                direct_answer=direct_answer,
                citations=report.citations,
                evidence=report.retrieved,
            )

            independent = {
                name: result.to_dict()
                for name, result in checks.items()
            }

            if not all(
                result.valid and result.passed
                for result in checks.values()
            ):

                report = replace(
                    report,
                    decision="abstain",
                    answer=None,
                    citations=[],
                    risk_score=1.0,
                    reason="Independent quality checks rejected the answer.",
                )

        events = (
            list(self.verifier.events)

            if isinstance(self.verifier, WindowNLIVerifier)

            else []
        )

        # Never reuse the old standard-retrieval
        # calibration signature for this experiment.
        report = replace(
            report,
            retrieval_score_scope=(
                f"research_experimental:{self.variant}"
            ),
        )

        return ResearchTrustReport(
            **vars(report),
            research_variant=self.variant,
            independent_checks=independent,
            direct_answer_proposal=direct_answer,
            generation_candidate=self.recorder.candidate,
            contextual_nli_events=events,
        )
