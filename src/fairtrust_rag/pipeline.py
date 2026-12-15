
"""End-to-end FairTrust-RAG orchestration."""

from pathlib import Path
from typing import List, Optional, Tuple, Union

from .config import Settings
from .conflicts import NLIConflictDetector, NoOpConflictDetector
from .embeddings import HashingEmbedder, SentenceTransformerEmbedder
from .generation import (
    AnswerGenerator,
    ExtractiveAnswerGenerator,
    OllamaAnswerGenerator,
)
from .hybrid import HybridRetriever
from .ingestion import chunk_documents, load_documents
from .models import (
    CitationVerification,
    ClaimVerification,
    SearchResult,
    TrustReport,
)
from .retrieval import InMemoryVectorStore, expand_query
from .trust import (
    apply_safety_gates,
    calculate_risk,
    decide,
)
from .verification import (
    LexicalEvidenceVerifier,
    NLIEvidenceVerifier,
    extract_claims,
)


class FairTrustRAG:
    """Risk-controlled hybrid retrieval-augmented generation."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        generator: Optional[AnswerGenerator] = None,
    ) -> None:

        self.settings = settings or Settings()

        # Initialise embedding model.
        if self.settings.embedding_provider == "sentence_transformers":

            embedder = SentenceTransformerEmbedder(
                self.settings.embedding_model
            )

        else:

            embedder = HashingEmbedder(
                self.settings.embedding_dimensions
            )

        # Initialise persistent vector storage.
        self.store = InMemoryVectorStore(embedder)

        # Initialise the configured retrieval strategy.
        if self.settings.retrieval_mode == "semantic":

            self.retriever = self.store

        else:

            self.retriever = HybridRetriever(
                vector_store=self.store,
                mode=self.settings.retrieval_mode,
                candidate_k=self.settings.hybrid_candidate_k,
                rrf_k=self.settings.rrf_k,
            )

        # Initialise answer generator.
        if generator is not None:

            self.generator = generator

        elif self.settings.generation_provider == "ollama":

            self.generator = OllamaAnswerGenerator(
                self.settings.ollama_model,
                self.settings.ollama_url,
                self.settings.ollama_timeout_seconds,
            )

        else:

            self.generator = ExtractiveAnswerGenerator()

        # Initialise claim verifier.
        if self.settings.verification_provider == "nli":

            self.verifier = NLIEvidenceVerifier(
                self.settings.verification_model,
                self.settings.minimum_nli_confidence,
            )

        else:

            self.verifier = LexicalEvidenceVerifier(
                self.settings.minimum_claim_support
            )

        # Initialise contradiction detector.
        if self.settings.conflict_detection_enabled:

            shared_model = getattr(
                self.verifier,
                "model",
                None,
            )

            self.conflict_detector = NLIConflictDetector(
                self.settings.verification_model,
                self.settings.minimum_conflict_confidence,
                self.settings.minimum_conflict_overlap,
                self.settings.maximum_conflict_pairs,
                cross_encoder=shared_model,
            )

        else:

            self.conflict_detector = NoOpConflictDetector()

    def ingest(
        self,
        path: Union[str, Path],
    ) -> int:
        """Load, chunk and index source documents."""

        documents = load_documents(path)

        chunks = chunk_documents(
            documents,
            self.settings.chunk_size,
            self.settings.chunk_overlap,
        )

        self.store.add(chunks)

        return len(chunks)

    def save_index(
        self,
        path: Union[str, Path],
    ) -> None:
        """Persist the validated vector index."""

        self.store.save(path)

    def load_index(
        self,
        path: Union[str, Path],
    ) -> int:
        """Load an existing validated vector index."""

        return self.store.load(path)

    def _has_sufficient_evidence(
        self,
        retrieved: List[SearchResult],
    ) -> bool:
        """Check semantic relevance independently of ranking order."""

        if not retrieved:
            return False

        # Hybrid rankings are ordered by RRF or BM25,
        # so the first result may not have the highest
        # semantic similarity.
        best_semantic_score = max(
            item.score
            for item in retrieved
        )

        return (
            best_semantic_score
            >= self.settings.minimum_retrieval_score
        )

    def _verify_citations(
        self,
        claims: List[str],
        citations: List[str],
        retrieved: List[SearchResult],
    ) -> Tuple[List[CitationVerification], float, float]:
        """Verify claims using only the cited evidence."""

        if (
            not self.settings.citation_verification_enabled
            or not claims
        ):
            return [], 0.0, 0.0

        cited_ids = set(citations)

        cited_evidence = [
            item
            for item in retrieved
            if item.chunk.chunk_id in cited_ids
        ]

        verified: List[ClaimVerification] = (
            self.verifier.verify(
                claims,
                cited_evidence,
            )
        )

        results = [
            CitationVerification(
                claim=item.claim,
                citation_id=item.evidence_chunk_id,
                status=item.status,
                support_score=item.support_score,
            )

            for item in verified
        ]

        supported = sum(
            item.status == "supported"
            and item.citation_id in cited_ids

            for item in results
        )

        precision = (
            supported / len(results)
            if results
            else 0.0
        )

        coverage = supported / len(claims)

        return results, precision, coverage

    def _abstain_without_evidence(
        self,
        question: str,
        retrieved: List[SearchResult],
        retrieval_attempts: int,
    ) -> TrustReport:
        """Return immediately when retrieval is insufficient."""

        return TrustReport(
            question=question,

            decision="abstain",

            answer=None,

            risk_score=1.0,

            reason=(
                "No retrieved passage met the "
                "minimum relevance threshold."
            ),

            citations=[],

            retrieved=retrieved,

            claims=[],

            conflict_score=0.0,

            conflicts=[],

            retrieval_attempts=retrieval_attempts,

            citation_verifications=[],

            citation_precision=0.0,

            citation_coverage=0.0,
        )

    def ask(
        self,
        question: str,
    ) -> TrustReport:
        """Retrieve, generate, verify and assess an answer."""

        if not question.strip():
            raise ValueError(
                "question cannot be empty"
            )

        # Stage 1: Configurable document retrieval.
        retrieved = self.retriever.search(
            question,
            self.settings.top_k,
        )

        retrieval_attempts = 1

        evidence_sufficient = (
            self._has_sufficient_evidence(
                retrieved
            )
        )

        # Stage 2: Retry retrieval if evidence is insufficient.
        if (
            self.settings.retrieval_retry_enabled
            and not evidence_sufficient
        ):

            retrieved = self.retriever.search_many(
                [
                    question,
                    expand_query(question),
                ],

                self.settings.retry_top_k,
            )

            retrieval_attempts = 2

            evidence_sufficient = (
                self._has_sufficient_evidence(
                    retrieved
                )
            )

        # Stage 3: Early abstention.
        #
        # Avoid generation and verification when
        # the retrieved evidence is insufficient.
        if not evidence_sufficient:

            return self._abstain_without_evidence(
                question=question,
                retrieved=retrieved,
                retrieval_attempts=retrieval_attempts,
            )

        # Stage 4: Detect conflicting evidence.
        conflict_score, conflicts = (
            self.conflict_detector.detect(
                retrieved
            )
        )

        conflict_detected = bool(conflicts)

        # Stage 5: Generate candidate answer.
        answer = self.generator.generate(
            question,
            retrieved,
        )

        # Stage 6: Extract and verify factual claims.
        extracted_claims = extract_claims(
            answer.text
        )

        claims = self.verifier.verify(
            extracted_claims,
            retrieved,
        )

        # Stage 7: Verify claims against cited evidence.
        (
            citation_verifications,
            citation_precision,
            citation_coverage,
        ) = self._verify_citations(
            extracted_claims,
            answer.citations,
            retrieved,
        )

        # Stage 8: Calculate baseline trust risk.
        risk = calculate_risk(
            retrieved,
            claims,
            answer,
            self.settings.minimum_retrieval_score,
            self.settings.risk_weights,
        )

        # Stage 9: Validate citation identifiers.
        retrieved_ids = {
            item.chunk.chunk_id
            for item in retrieved
        }

        cited_ids = set(
            answer.citations
        )

        invalid_citations = (
            cited_ids - retrieved_ids
        )

        # Stage 10: Mandatory citation safety gate.
        citation_gate_failed = (
            self.settings.citation_verification_enabled

            and (
                not extracted_claims

                or not cited_ids

                or bool(invalid_citations)

                or len(citation_verifications)
                != len(extracted_claims)

                or citation_coverage != 1.0

                or any(
                    item.status != "supported"

                    or item.citation_id not in cited_ids

                    for item in citation_verifications
                )
            )
        )

        if citation_gate_failed:

            risk = 1.0

        # Stage 11: Apply evidence and conflict safety gates.
        risk = apply_safety_gates(
            risk,

            evidence_sufficient,

            conflict_score
            if conflict_detected
            else 0.0,
        )

        # Stage 12: Select the final decision.
        decision, reason = decide(
            risk,
            self.settings.maximum_answer_risk,
            evidence_sufficient,
            conflict_detected,
        )

        # Provide a specific explanation for citation failures.
        if (
            citation_gate_failed
            and evidence_sufficient
            and not conflict_detected
        ):

            decision = "abstain"

            reason = (
                "The answer failed mandatory "
                "citation verification."
            )

        # Stage 13: Return the explainable trust report.
        return TrustReport(
            question=question,

            decision=decision,

            answer=(
                answer.text
                if decision == "answer"
                else None
            ),

            risk_score=risk,

            reason=reason,

            citations=(
                answer.citations
                if decision == "answer"
                else []
            ),

            retrieved=retrieved,

            claims=claims,

            conflict_score=conflict_score,

            conflicts=conflicts,

            retrieval_attempts=retrieval_attempts,

            citation_verifications=citation_verifications,

            citation_precision=citation_precision,

            citation_coverage=citation_coverage,
        )
