
"""Risk-controlled FairTrust-RAG orchestration."""

import math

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
    SearchResult,
    TrustReport,
)
from .reranking import CrossEncoderReranker
from .retrieval import InMemoryVectorStore, expand_query
from .trust import apply_safety_gates, calculate_risk, decide
from .verification import (
    LexicalEvidenceVerifier,
    NLIEvidenceVerifier,
    extract_claims,
)


class FairTrustRAG:
    """Hybrid RAG with neural reranking and reliability gates."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        generator: Optional[AnswerGenerator] = None,
        reranker: Optional[CrossEncoderReranker] = None,
    ) -> None:

        self.settings = settings or Settings()

        # Embedding model.
        if self.settings.embedding_provider == "sentence_transformers":
            embedder = SentenceTransformerEmbedder(
                self.settings.embedding_model
            )
        else:
            embedder = HashingEmbedder(
                self.settings.embedding_dimensions
            )

        self.store = InMemoryVectorStore(embedder)

        # Retrieval strategy.
        if self.settings.retrieval_mode == "semantic":
            self.retriever = self.store
        else:
            self.retriever = HybridRetriever(
                vector_store=self.store,
                mode=self.settings.retrieval_mode,
                candidate_k=self.settings.hybrid_candidate_k,
                rrf_k=self.settings.rrf_k,
            )

        # Optional cross-encoder reranker.
        self.reranker = None

        if self.settings.reranking_enabled:
            self.reranker = (
                reranker
                if reranker is not None
                else CrossEncoderReranker(
                    model_name=self.settings.reranker_model,
                    batch_size=self.settings.reranker_batch_size,
                    minimum_score=self.settings.minimum_reranker_score,
                )
            )

        # Answer generator.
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

        # Claim verifier.
        if self.settings.verification_provider == "nli":
            self.verifier = NLIEvidenceVerifier(
                self.settings.verification_model,
                self.settings.minimum_nli_confidence,
            )
        else:
            self.verifier = LexicalEvidenceVerifier(
                self.settings.minimum_claim_support
            )

        # Conflict detector.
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

        self.store.save(path)

    def load_index(
        self,
        path: Union[str, Path],
    ) -> int:

        return self.store.load(path)

    def _retrieve(
        self,
        question: str,
        top_k: int,
        retry: bool = False,
    ) -> List[SearchResult]:
        """Retrieve candidates and optionally rerank them."""

        candidate_k = top_k

        if self.reranker is not None:
            candidate_k = max(
                top_k,
                self.settings.reranker_candidate_k,
            )

        if retry:
            queries = list(dict.fromkeys([
                question,
                expand_query(question),
            ]))

            retrieved = self.retriever.search_many(
                queries,
                candidate_k,
            )
        else:
            retrieved = self.retriever.search(
                question,
                candidate_k,
            )

        if self.reranker is not None:
            # Always rerank against the original question.
            retrieved = self.reranker.rerank(
                question,
                retrieved,
                top_k=top_k,
            )

        return retrieved[:top_k]

    def _has_sufficient_evidence(
        self,
        retrieved: List[SearchResult],
    ) -> bool:

        if not retrieved:
            return False

        scores = [
            item.score
            for item in retrieved
        ]

        if any(
            not math.isfinite(score)
            or not 0 <= score <= 1
            for score in scores
        ):
            return False

        # Neural scores never replace cosine similarity.
        return (
            max(scores)
            >= self.settings.minimum_retrieval_score
        )

    def _verify_citations(
        self,
        claims: List[str],
        citations: List[str],
        retrieved: List[SearchResult],
        claim_citations: Optional[List[List[str]]] = None,
    ) -> Tuple[List[CitationVerification], float, float]:
        """Verify individual claim-to-citation relationships."""

        if (
            not self.settings.citation_verification_enabled
            or not claims
        ):
            return [], 0.0, 0.0

        evidence_by_id = {
            item.chunk.chunk_id: item
            for item in retrieved
        }

        cited_ids = set(citations)

        if not cited_ids:
            return [], 0.0, 0.0

        # Legacy generator compatibility.
        if claim_citations is None:
            if len(cited_ids) == 1:
                claim_citations = [
                    list(citations)
                    for _ in claims
                ]
            elif len(claims) == 1:
                claim_citations = [list(citations)]
            else:
                return [], 0.0, 0.0

        if len(claim_citations) != len(claims):
            return [], 0.0, 0.0

        mapped_ids = {
            citation
            for ids in claim_citations
            for citation in ids
        }

        if mapped_ids != cited_ids:
            return [], 0.0, 0.0

        results = []

        supported_claims = 0
        valid_links = 0
        total_links = 0

        for claim, ids in zip(claims, claim_citations):

            ids = list(dict.fromkeys(ids))

            if not ids:
                results.append(
                    CitationVerification(
                        claim=claim,
                        citation_id=None,
                        status="insufficient_evidence",
                        support_score=0.0,
                    )
                )
                continue

            claim_supported = False

            for citation_id in ids:

                total_links += 1

                evidence = evidence_by_id.get(
                    citation_id
                )

                if evidence is None:
                    results.append(
                        CitationVerification(
                            claim=claim,
                            citation_id=citation_id,
                            status="insufficient_evidence",
                            support_score=0.0,
                        )
                    )
                    continue

                verified = self.verifier.verify(
                    [claim],
                    [evidence],
                )

                if len(verified) != 1:
                    results.append(
                        CitationVerification(
                            claim=claim,
                            citation_id=citation_id,
                            status="insufficient_evidence",
                            support_score=0.0,
                        )
                    )
                    continue

                item = verified[0]

                score_valid = (
                    math.isfinite(item.support_score)
                    and 0 <= item.support_score <= 1
                )

                supported = (
                    item.claim == claim
                    and item.status == "supported"
                    and item.evidence_chunk_id == citation_id
                    and score_valid
                )

                if supported:
                    valid_links += 1
                    claim_supported = True
                    status = "supported"

                elif (
                    item.claim == claim
                    and item.status == "contradicted"
                    and score_valid
                ):
                    status = "contradicted"

                else:
                    status = "insufficient_evidence"

                results.append(
                    CitationVerification(
                        claim=claim,
                        citation_id=citation_id,
                        status=status,
                        support_score=(
                            item.support_score
                            if score_valid
                            else 0.0
                        ),
                    )
                )

            if claim_supported:
                supported_claims += 1

        precision = (
            valid_links / total_links
            if total_links
            else 0.0
        )

        coverage = (
            supported_claims / len(claims)
        )

        return results, precision, coverage

    def _abstain_without_evidence(
        self,
        question: str,
        retrieved: List[SearchResult],
        retrieval_attempts: int,
    ) -> TrustReport:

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
        )

    def ask(
        self,
        question: str,
    ) -> TrustReport:

        if not question.strip():
            raise ValueError(
                "question cannot be empty"
            )

        # Stage 1: Retrieval and neural reranking.
        retrieved = self._retrieve(
            question,
            self.settings.top_k,
        )

        retrieval_attempts = 1

        evidence_sufficient = (
            self._has_sufficient_evidence(retrieved)
        )

        # Stage 2: Retry with expanded queries.
        if (
            self.settings.retrieval_retry_enabled
            and not evidence_sufficient
        ):
            retrieved = self._retrieve(
                question,
                self.settings.retry_top_k,
                retry=True,
            )

            retrieval_attempts = 2

            evidence_sufficient = (
                self._has_sufficient_evidence(retrieved)
            )

        # Stage 3: Early abstention.
        if not evidence_sufficient:
            return self._abstain_without_evidence(
                question,
                retrieved,
                retrieval_attempts,
            )

        # Stage 4: Evidence contradiction detection.
        conflict_score, conflicts = (
            self.conflict_detector.detect(retrieved)
        )

        conflict_detected = bool(conflicts)

        # Stage 5: Evidence-grounded generation.
        answer = self.generator.generate(
            question,
            retrieved,
        )

        # Stage 6: Factual claim verification.
        extracted_claims = extract_claims(
            answer.text
        )

        claims = self.verifier.verify(
            extracted_claims,
            retrieved,
        )

        claims_valid = (
            len(claims) == len(extracted_claims)
            and all(
                item.claim == claim
                and math.isfinite(item.support_score)
                and 0 <= item.support_score <= 1
                for item, claim in zip(
                    claims,
                    extracted_claims,
                )
            )
        )

        # Stage 7: Individual citation verification.
        (
            citation_verifications,
            citation_precision,
            citation_coverage,
        ) = self._verify_citations(
            extracted_claims,
            answer.citations,
            retrieved,
            answer.claim_citations,
        )

        # Stage 8: Trust risk calculation.
        risk = calculate_risk(
            retrieved,
            claims,
            answer,
            self.settings.minimum_retrieval_score,
            self.settings.risk_weights,
        )

        if not claims_valid:
            risk = 1.0

        retrieved_ids = {
            item.chunk.chunk_id
            for item in retrieved
        }

        cited_ids = set(answer.citations)

        invalid_citations = (
            cited_ids - retrieved_ids
        )

        # Stage 9: Mandatory citation gate.
        citation_gate_failed = (
            self.settings.citation_verification_enabled
            and (
                not extracted_claims
                or not cited_ids
                or bool(invalid_citations)
                or not citation_verifications
                or citation_precision != 1.0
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

        # Stage 10: Mandatory safety checks.
        risk = apply_safety_gates(
            risk,
            evidence_sufficient,
            conflict_score
            if conflict_detected
            else 0.0,
        )

        # Stage 11: Selective answering.
        decision, reason = decide(
            risk,
            self.settings.maximum_answer_risk,
            evidence_sufficient,
            conflict_detected,
        )

        if (
            citation_gate_failed
            and not conflict_detected
        ):
            decision = "abstain"
            reason = (
                "The answer failed mandatory "
                "citation verification."
            )

        # Stage 12: Explainable trust report.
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
