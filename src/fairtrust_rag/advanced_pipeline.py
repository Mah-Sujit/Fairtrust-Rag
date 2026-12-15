
"""Experimental advanced FairTrust-RAG pipeline."""

from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from .claims import (
    AtomicAnswerGenerator,
    AtomicClaimDecomposer,
)
from .config import Settings
from .generation import AnswerGenerator
from .models import SearchResult, TrustReport
from .pipeline import FairTrustRAG
from .query_analysis import QueryAnalysis, QueryAnalyzer
from .reasoning import (
    BridgeAnswerGenerator,
    BridgeProof,
    BridgeReasoner,
)
from .reranking import CrossEncoderReranker
from .uncertainty import (
    UncertaintyEstimator,
    UncertaintyFeatures,
)


@dataclass(frozen=True)
class AdvancedTrustReport(TrustReport):

    query_analysis: Optional[QueryAnalysis] = None

    bridge_candidate: Optional[BridgeProof] = None

    uncertainty: Optional[UncertaintyFeatures] = None

    retrieval_trace: List[dict] = field(
        default_factory=list
    )

    retrieval_score_scope: str = "standard"

    atomic_decomposition_enabled: bool = False

    def to_dict(self):

        result = super().to_dict()

        result.update({
            "query_analysis": (
                asdict(self.query_analysis)
                if self.query_analysis is not None
                else None
            ),

            # A candidate chain is not an accepted
            # proof unless the final decision is answer.
            "bridge_candidate": (
                asdict(self.bridge_candidate)
                if self.bridge_candidate is not None
                else None
            ),

            "uncertainty": (
                asdict(self.uncertainty)
                if self.uncertainty is not None
                else None
            ),

            "retrieval_trace": self.retrieval_trace,

            "retrieval_score_scope": (
                self.retrieval_score_scope
            ),

            "atomic_decomposition_enabled": (
                self.atomic_decomposition_enabled
            ),
        })

        return result


class AdvancedFairTrustRAG(FairTrustRAG):
    """Experimental extension of the existing RAG engine."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        generator: Optional[AnswerGenerator] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        enable_atomic_decomposition: bool = True,
    ) -> None:

        super().__init__(
            settings=settings,
            generator=generator,
            reranker=reranker,
        )

        self.query_analyzer = QueryAnalyzer()

        self.reasoner = BridgeReasoner(
            minimum_retrieval_score=(
                self.settings.minimum_retrieval_score
            )
        )

        self.uncertainty_estimator = (
            UncertaintyEstimator()
        )

        self._trace = ContextVar(
            "fairtrust_retrieval_trace",
            default=None,
        )

        # Atomic decomposition requires NLI.
        # Never substitute weak lexical verification.
        self.atomic_decomposition_enabled = (
            enable_atomic_decomposition
            and self.settings.verification_provider == "nli"
        )

        if self.atomic_decomposition_enabled:

            decomposer = AtomicClaimDecomposer(
                verifier=self.verifier,
                minimum_confidence=0.90,
            )

            self.generator = AtomicAnswerGenerator(
                self.generator,
                decomposer,
            )

        self.generator = BridgeAnswerGenerator(
            generator=self.generator,
            analyzer=self.query_analyzer,
            reasoner=self.reasoner,
        )

    def _search_step(
        self,
        query: str,
        top_k: int,
        retry: bool,
        stage: str,
    ) -> List[SearchResult]:

        results = super()._retrieve(
            query,
            top_k,
            retry=retry,
        )

        trace = self._trace.get()

        if trace is not None:

            trace.append({
                "stage": stage,
                "query": query,
                "retry": retry,
                "requested_top_k": top_k,
                "retrieved_chunk_ids": [
                    item.chunk.chunk_id
                    for item in results
                ],
                "semantic_scores": [
                    item.score
                    for item in results
                ],
            })

        return results

    @staticmethod
    def _merge_evidence(
        first: List[SearchResult],
        second: List[SearchResult],
    ) -> List[SearchResult]:

        merged = {}

        for item in [*first, *second]:

            identifier = item.chunk.chunk_id

            current = merged.get(identifier)

            if (
                current is None
                or item.score > current.score
            ):

                merged[identifier] = item

        # Preserve insertion order, rather than globally
        # reranking away the evidence for an earlier hop.
        return list(merged.values())

    def _retrieve(
        self,
        question: str,
        top_k: int,
        retry: bool = False,
    ) -> List[SearchResult]:

        analysis = self.query_analyzer.analyze(
            question
        )

        if not analysis.requires_multi_hop:

            return self._search_step(
                question,
                top_k,
                retry,
                stage="standard",
            )

        # Hop 1: Resolve an intermediate entity.
        first = self._search_step(
            analysis.first_hop_query,
            top_k,
            retry,
            stage="hop_1_location",
        )

        intermediate = self.reasoner.intermediate(
            analysis.bridge_subject,
            first,
        )

        if intermediate is None:
            return first

        # Hop 2: Search for a fact about that entity.
        second_query = (
            f"What is the capital of {intermediate}?"
        )

        second = self._search_step(
            second_query,
            top_k,
            retry,
            stage="hop_2_capital",
        )

        # Retain evidence for both hops.
        # The maximum number is 2 * top_k.
        return self._merge_evidence(
            first,
            second,
        )

    def ask(
        self,
        question: str,
    ) -> AdvancedTrustReport:

        analysis = self.query_analyzer.analyze(
            question
        )

        trace = []

        token = self._trace.set(trace)

        try:

            # All existing verification and mandatory
            # reliability checks remain active.
            report = super().ask(
                question
            )

        finally:

            self._trace.reset(token)

        bridge_candidate = None

        if analysis.requires_multi_hop:

            bridge_candidate = self.reasoner.resolve(
                analysis.bridge_subject,
                report.retrieved,
            )

        uncertainty = (
            self.uncertainty_estimator.estimate(report)
        )

        return AdvancedTrustReport(
            **vars(report),

            query_analysis=analysis,

            bridge_candidate=bridge_candidate,

            uncertainty=uncertainty,

            retrieval_trace=trace,

            retrieval_score_scope=(
                "hop_query_or_expanded_query"
                if analysis.requires_multi_hop
                else "standard"
            ),

            atomic_decomposition_enabled=(
                self.atomic_decomposition_enabled
            ),
        )
