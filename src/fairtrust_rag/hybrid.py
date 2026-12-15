
"""Unified semantic, BM25 and hybrid retrieval."""

from dataclasses import replace
from typing import List, Optional, Sequence, Tuple

from .bm25 import BM25Index, tokenize
from .fusion import reciprocal_rank_fusion
from .models import Chunk, SearchResult
from .retrieval import (
    InMemoryVectorStore,
    QUESTION_WORDS,
)


class HybridRetriever:
    """Combine lexical and semantic document retrieval.

    Supported modes:
        semantic: Cosine similarity ranking.
        bm25: Lexical ranking with semantic safety scores.
        hybrid: Reciprocal Rank Fusion of both retrievers.
    """

    SUPPORTED_MODES = {
        "semantic",
        "bm25",
        "hybrid",
    }

    def __init__(
        self,
        vector_store: InMemoryVectorStore,
        mode: str = "hybrid",
        candidate_k: int = 10,
        rrf_k: int = 60,
    ) -> None:

        if mode not in self.SUPPORTED_MODES:
            raise ValueError(
                "Retrieval mode must be "
                "'semantic', 'bm25', or 'hybrid'"
            )

        if (
            isinstance(candidate_k, bool)
            or not isinstance(candidate_k, int)
            or candidate_k <= 0
        ):
            raise ValueError(
                "candidate_k must be a positive integer"
            )

        if (
            isinstance(rrf_k, bool)
            or not isinstance(rrf_k, int)
            or rrf_k <= 0
        ):
            raise ValueError(
                "rrf_k must be a positive integer"
            )

        self.vector_store = vector_store

        self.mode = mode

        self.candidate_k = candidate_k

        self.rrf_k = rrf_k

        # Independent lexical retrieval index.
        self.bm25_index = BM25Index()

        # Track indexed documents to avoid unnecessary
        # rebuilding of the BM25 index.
        self._indexed_chunks: Optional[
            Tuple[Chunk, ...]
        ] = None

    def _sync_bm25(self) -> None:
        """Synchronize lexical and semantic indexes."""

        chunks = self.vector_store.chunks

        if chunks != self._indexed_chunks:

            self.bm25_index.build(chunks)

            self._indexed_chunks = chunks

    @staticmethod
    def _lexical_query(query: str) -> str:
        """Remove common question words from lexical queries."""

        terms = [
            term
            for term in tokenize(query)
            if term not in QUESTION_WORDS
        ]

        return " ".join(terms)

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        """Validate the requested number of results."""

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[SearchResult]:
        """Retrieve passages using the selected ranking mode."""

        self._validate_top_k(top_k)

        # Empty queries cannot retrieve meaningful evidence.
        if not query.strip():
            return []

        # An empty index cannot provide evidence.
        if len(self.vector_store) == 0:
            return []

        # Stage 1: Preserve semantic-only retrieval mode.
        if self.mode == "semantic":

            return self.vector_store.search(
                query,
                top_k,
            )

        # Stage 2: Synchronize the BM25 index.
        self._sync_bm25()

        candidate_count = max(
            top_k,
            self.candidate_k,
        )

        # Stage 3: Calculate semantic similarity for
        # all indexed chunks.
        #
        # This ensures that BM25-only candidates also
        # retain valid semantic safety scores.
        all_semantic_results = (
            self.vector_store.search(
                query,
                top_k=len(self.vector_store),
            )
        )

        semantic_scores = {
            result.chunk.chunk_id: result.score

            for result in all_semantic_results
        }

        # Exclude zero-similarity results from
        # contributing to semantic rank fusion.
        semantic_results = [
            result
            for result in all_semantic_results
            if result.score > 0.0
        ][:candidate_count]

        # Stage 4: Retrieve lexical candidates.
        lexical_query = self._lexical_query(
            query
        )

        lexical_results = (
            self.bm25_index.search(
                lexical_query,
                top_k=candidate_count,
            )
        )

        lexical_scores = {
            result.chunk.chunk_id: result.score

            for result in lexical_results
        }

        # Stage 5: BM25-only ranking mode.
        #
        # Preserve cosine similarity separately so that
        # the risk controller never receives BM25 scores
        # as semantic confidence values.
        if self.mode == "bm25":

            return [
                SearchResult(
                    chunk=result.chunk,

                    score=semantic_scores.get(
                        result.chunk.chunk_id,
                        0.0,
                    ),

                    bm25_score=result.score,

                    rrf_score=None,
                )

                for result in lexical_results[:top_k]
            ]

        # Stage 6: Reciprocal Rank Fusion.
        fused_results = reciprocal_rank_fusion(
            rankings=[
                semantic_results,
                lexical_results,
            ],

            top_k=top_k,

            k=self.rrf_k,
        )

        # Stage 7: Preserve all independent retrieval
        # scores in the final SearchResult objects.
        results = []

        for result in fused_results:

            chunk_id = result.chunk.chunk_id

            results.append(
                SearchResult(
                    chunk=result.chunk,

                    score=semantic_scores.get(
                        chunk_id,
                        0.0,
                    ),

                    bm25_score=lexical_scores.get(
                        chunk_id
                    ),

                    rrf_score=result.score,
                )
            )

        # Results remain ordered by RRF ranking,
        # not by cosine similarity.
        return results

    def _ranking_score(
        self,
        result: SearchResult,
    ) -> float:
        """Return the score associated with the active mode."""

        if self.mode == "bm25":

            return result.bm25_score or 0.0

        if self.mode == "hybrid":

            return result.rrf_score or 0.0

        return result.score

    def search_many(
        self,
        queries: Sequence[str],
        top_k: int = 3,
    ) -> List[SearchResult]:
        """Merge retrieval results from multiple query attempts."""

        self._validate_top_k(top_k)

        if not queries:
            return []

        # Preserve existing semantic retry behavior.
        if self.mode == "semantic":

            return self.vector_store.search_many(
                queries,
                top_k,
            )

        best_by_chunk = {}

        for query in queries:

            if not query.strip():
                continue

            results = self.search(
                query,

                top_k=max(
                    top_k,
                    self.candidate_k,
                ),
            )

            for result in results:

                chunk_id = result.chunk.chunk_id

                previous = best_by_chunk.get(
                    chunk_id
                )

                if previous is None:

                    best_by_chunk[chunk_id] = (
                        result
                    )

                    continue

                # Keep the result with the strongest
                # ranking score.
                if (
                    self._ranking_score(result)
                    > self._ranking_score(previous)
                ):

                    winner = result

                else:

                    winner = previous

                # Retain the strongest observed semantic
                # similarity across retrieval attempts.
                best_by_chunk[chunk_id] = replace(
                    winner,

                    score=max(
                        previous.score,
                        result.score,
                    ),
                )

        # Deterministic sorting and deduplication.
        ranked = sorted(
            best_by_chunk.values(),

            key=lambda result: (
                -self._ranking_score(result),

                result.chunk.chunk_id,
            ),
        )

        return ranked[:top_k]
