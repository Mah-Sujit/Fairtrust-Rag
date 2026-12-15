
"""Validated in-memory vector retrieval and index persistence."""

import hashlib
import json
import math
import os
import re
import tempfile

from pathlib import Path
from typing import List, Sequence, Tuple, Union

from .embeddings import Embedder
from .models import Chunk, SearchResult


INDEX_VERSION = 1


QUESTION_WORDS = {
    "a", "an", "are", "do", "does", "how", "is",
    "should", "the", "what", "when", "where",
    "which", "who", "why",
}


def expand_query(query: str) -> str:
    """Create a deterministic content-focused retry query."""

    terms = [
        term
        for term in re.findall(
            r"[a-z0-9]+",
            query.lower(),
        )
        if term not in QUESTION_WORDS
    ]

    return " ".join(terms) or query


def cosine_similarity(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    """Calculate cosine similarity between equal-sized vectors."""

    if len(left) != len(right):
        raise ValueError(
            "Embedding dimensions do not match"
        )

    left_norm = math.sqrt(
        sum(x * x for x in left)
    )

    right_norm = math.sqrt(
        sum(x * x for x in right)
    )

    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0

    dot_product = sum(
        a * b
        for a, b in zip(left, right)
    )

    similarity = (
        dot_product / (left_norm * right_norm)
    )

    return max(
        -1.0,
        min(1.0, similarity),
    )


def text_checksum(text: str) -> str:
    """Generate a deterministic SHA-256 text checksum."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


class InMemoryVectorStore:
    """Vector storage with validated, versioned persistence."""

    def __init__(
        self,
        embedder: Embedder,
    ) -> None:

        self.embedder = embedder

        self._records: List[
            Tuple[Chunk, List[float]]
        ] = []

        self._metadata = None

    def _embedding_metadata(self) -> dict:
        """Identify the active embedding implementation."""

        if self._metadata is None:

            probe = self.embedder.embed(
                "FairTrust embedding dimension check"
            )

            dimension = len(probe)

            if dimension <= 0:
                raise ValueError(
                    "Embedding dimension must be positive"
                )

            self._validate_vector(
                probe,
                dimension,
            )

            self._metadata = {
                "provider": type(
                    self.embedder
                ).__name__,

                "model_name": getattr(
                    self.embedder,
                    "model_name",
                    None,
                ),

                "dimensions": dimension,
            }

        return dict(self._metadata)

    @staticmethod
    def _validate_vector(
        vector: Sequence[float],
        expected_dimension: int,
    ) -> List[float]:
        """Reject incompatible or invalid embedding vectors."""

        if len(vector) != expected_dimension:
            raise ValueError(
                f"Invalid vector dimensions: "
                f"expected {expected_dimension}, "
                f"received {len(vector)}"
            )

        validated = []

        for value in vector:

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise ValueError(
                    "Embedding contains a non-numeric value"
                )

            value = float(value)

            if not math.isfinite(value):
                raise ValueError(
                    "Embedding contains NaN or infinity"
                )

            validated.append(value)

        return validated

    def add(
        self,
        chunks: Sequence[Chunk],
    ) -> None:
        """Validate and add new document chunks."""

        if not chunks:
            return

        dimensions = self._embedding_metadata()[
            "dimensions"
        ]

        existing_ids = {
            chunk.chunk_id
            for chunk, _ in self._records
        }

        pending = []

        for chunk in chunks:

            if chunk.chunk_id in existing_ids:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk.chunk_id}"
                )

            vector = self.embedder.embed(
                chunk.text
            )

            vector = self._validate_vector(
                vector,
                dimensions,
            )

            pending.append(
                (chunk, vector)
            )

            existing_ids.add(
                chunk.chunk_id
            )

        # Update only after every new record is validated.
        self._records.extend(pending)

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[SearchResult]:
        """Retrieve the most relevant indexed chunks."""

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        if (
            not query.strip()
            or not self._records
        ):
            return []

        dimensions = self._embedding_metadata()[
            "dimensions"
        ]

        query_vector = self._validate_vector(
            self.embedder.embed(query),
            dimensions,
        )

        ranked = sorted(
            (
                SearchResult(
                    chunk=chunk,

                    score=max(
                        0.0,
                        cosine_similarity(
                            query_vector,
                            vector,
                        ),
                    ),
                )

                for chunk, vector in self._records
            ),

            key=lambda result: result.score,

            reverse=True,
        )

        return ranked[:top_k]

    def search_many(
        self,
        queries: Sequence[str],
        top_k: int = 3,
    ) -> List[SearchResult]:
        """Merge retrieval results across multiple queries."""

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        best_by_chunk = {}

        for query in queries:

            for result in self.search(
                query,
                top_k,
            ):

                chunk_id = result.chunk.chunk_id

                previous = best_by_chunk.get(
                    chunk_id
                )

                if (
                    previous is None
                    or result.score > previous.score
                ):
                    best_by_chunk[chunk_id] = result

        return sorted(
            best_by_chunk.values(),

            key=lambda result: result.score,

            reverse=True,
        )[:top_k]

    @property
    def chunks(self) -> Tuple[Chunk, ...]:
        """Expose indexed chunks for lexical and hybrid retrieval."""

        return tuple(
            chunk
            for chunk, _ in self._records
        )

    def __len__(self) -> int:
        """Return the number of indexed chunks."""

        return len(self._records)

    def save(
        self,
        path: Union[str, Path],
    ) -> None:
        """Save a versioned index using atomic replacement."""

        destination = Path(path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        metadata = self._embedding_metadata()

        records = []

        for chunk, vector in self._records:

            records.append({
                "chunk": {
                    "chunk_id": chunk.chunk_id,

                    "document_id": chunk.document_id,

                    "text": chunk.text,

                    "source": chunk.source,

                    "metadata": chunk.metadata,
                },

                "text_checksum": text_checksum(
                    chunk.text
                ),

                "vector": self._validate_vector(
                    vector,
                    metadata["dimensions"],
                ),
            })

        payload = {
            "index_version": INDEX_VERSION,

            "embedding": metadata,

            "record_count": len(records),

            "records": records,
        }

        temporary_path = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:

                temporary_path = Path(
                    handle.name
                )

                json.dump(
                    payload,
                    handle,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )

                handle.flush()

                os.fsync(
                    handle.fileno()
                )

            # Replace the old index only after saving succeeds.
            os.replace(
                temporary_path,
                destination,
            )

        finally:

            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

    def load(
        self,
        path: Union[str, Path],
    ) -> int:
        """Load an index after validating its complete contents."""

        source = Path(path)

        if not source.is_file():
            raise FileNotFoundError(
                f"Vector index not found: {source}"
            )

        try:

            payload = json.loads(
                source.read_text(
                    encoding="utf-8"
                )
            )

        except (
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as exc:

            raise ValueError(
                f"Corrupted vector index: {source}"
            ) from exc

        if not isinstance(payload, dict):
            raise ValueError(
                "Unsupported legacy index format. "
                "Rebuild the vector index."
            )

        if (
            payload.get("index_version")
            != INDEX_VERSION
        ):
            raise ValueError(
                "Unsupported vector index version. "
                "Rebuild the vector index."
            )

        expected_metadata = (
            self._embedding_metadata()
        )

        if (
            payload.get("embedding")
            != expected_metadata
        ):
            raise ValueError(
                "Embedding model compatibility check failed. "
                "Rebuild the vector index using the active model."
            )

        records = payload.get("records")

        if not isinstance(records, list):
            raise ValueError(
                "Invalid vector index records"
            )

        if (
            payload.get("record_count")
            != len(records)
        ):
            raise ValueError(
                "Vector index record count does not match"
            )

        validated_records = []

        seen_ids = set()

        for record in records:

            if not isinstance(record, dict):
                raise ValueError(
                    "Invalid index record"
                )

            chunk_data = record.get("chunk")

            if not isinstance(chunk_data, dict):
                raise ValueError(
                    "Invalid chunk record"
                )

            required_fields = (
                "chunk_id",
                "document_id",
                "text",
                "source",
            )

            if any(
                not isinstance(
                    chunk_data.get(field),
                    str,
                )

                for field in required_fields
            ):
                raise ValueError(
                    "Missing or invalid chunk fields"
                )

            chunk_id = chunk_data["chunk_id"]

            if chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk_id}"
                )

            expected_checksum = text_checksum(
                chunk_data["text"]
            )

            if (
                record.get("text_checksum")
                != expected_checksum
            ):
                raise ValueError(
                    f"Text checksum mismatch: {chunk_id}"
                )

            vector = record.get("vector")

            if not isinstance(vector, list):
                raise ValueError(
                    f"Invalid vector: {chunk_id}"
                )

            vector = self._validate_vector(
                vector,

                expected_metadata["dimensions"],
            )

            metadata = chunk_data.get(
                "metadata",
                {},
            )

            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Invalid chunk metadata: {chunk_id}"
                )

            chunk = Chunk(
                chunk_id=chunk_id,

                document_id=chunk_data[
                    "document_id"
                ],

                text=chunk_data["text"],

                source=chunk_data["source"],

                metadata=metadata,
            )

            validated_records.append(
                (chunk, vector)
            )

            seen_ids.add(chunk_id)

        # Preserve the old in-memory index if validation fails.
        self._records = validated_records

        return len(self._records)
