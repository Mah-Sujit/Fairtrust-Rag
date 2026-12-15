
"""BM25 lexical retrieval for FairTrust-RAG."""

import math
import re

from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

from .models import Chunk, SearchResult


def tokenize(text: str) -> List[str]:
    """Convert text into normalized lexical tokens."""

    return re.findall(
        r"\w+",
        text.lower(),
        flags=re.UNICODE,
    )


class BM25Index:
    """In-memory BM25 index with inverted postings."""

    def __init__(
        self,
        chunks: Sequence[Chunk] = (),
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:

        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be positive and finite")

        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.k1 = k1
        self.b = b

        self._chunks: List[Chunk] = []

        self._document_lengths: List[int] = []

        self._postings: Dict[
            str,
            List[Tuple[int, int]],
        ] = {}

        self._idf: Dict[str, float] = {}

        self._average_document_length = 0.0

        self.build(chunks)

    def build(
        self,
        chunks: Sequence[Chunk],
    ) -> None:
        """Build an inverted index and calculate IDF."""

        indexed_chunks = list(chunks)

        document_lengths = []

        postings = defaultdict(list)

        seen_ids = set()

        for index, chunk in enumerate(indexed_chunks):

            if chunk.chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk.chunk_id}"
                )

            seen_ids.add(chunk.chunk_id)

            tokens = tokenize(chunk.text)

            document_lengths.append(len(tokens))

            frequencies = Counter(tokens)

            for term, frequency in frequencies.items():

                postings[term].append(
                    (index, frequency)
                )

        document_count = len(indexed_chunks)

        average_length = (
            sum(document_lengths) / document_count
            if document_count
            else 0.0
        )

        idf = {}

        for term, entries in postings.items():

            document_frequency = len(entries)

            idf[term] = math.log(
                1.0
                + (
                    document_count
                    - document_frequency
                    + 0.5
                )
                / (
                    document_frequency + 0.5
                )
            )

        # Update the index after successful construction.
        self._chunks = indexed_chunks
        self._document_lengths = document_lengths
        self._postings = dict(postings)
        self._idf = idf
        self._average_document_length = average_length

    @property
    def document_count(self) -> int:
        """Number of indexed chunks."""

        return len(self._chunks)

    @property
    def average_document_length(self) -> float:
        """Average number of tokens per chunk."""

        return self._average_document_length

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[SearchResult]:
        """Rank matching chunks using BM25."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not self._chunks:
            return []

        if self._average_document_length <= 0:
            return []

        # Count each distinct query term once.
        query_terms = list(
            dict.fromkeys(tokenize(query))
        )

        if not query_terms:
            return []

        scores: Dict[int, float] = defaultdict(float)

        for term in query_terms:

            entries = self._postings.get(term)

            if not entries:
                continue

            idf = self._idf[term]

            for index, frequency in entries:

                document_length = (
                    self._document_lengths[index]
                )

                length_ratio = (
                    document_length
                    / self._average_document_length
                )

                normalization = self.k1 * (
                    1 - self.b
                    + self.b * length_ratio
                )

                numerator = frequency * (
                    self.k1 + 1
                )

                denominator = (
                    frequency + normalization
                )

                scores[index] += (
                    idf * numerator / denominator
                )

        results = [
            SearchResult(
                chunk=self._chunks[index],
                score=score,
            )
            for index, score in scores.items()
            if score > 0.0
        ]

        # Deterministic ordering when scores are tied.
        results.sort(
            key=lambda result: (
                -result.score,
                result.chunk.chunk_id,
            )
        )

        return results[:top_k]

    def __len__(self) -> int:

        return self.document_count
