
"""Embedding interfaces and local implementations."""

import hashlib
import math
import re

from abc import ABC, abstractmethod
from typing import List


TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+"
)


class Embedder(ABC):
    """Abstract embedding interface."""

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_many(
        self,
        texts: List[str],
    ) -> List[List[float]]:
        """Default sequential batch embedding."""

        return [
            self.embed(text)
            for text in texts
        ]


class HashingEmbedder(Embedder):
    """Deterministic signed feature hashing baseline."""

    model_name = "signed-blake2b-v2"

    def __init__(
        self,
        dimensions: int = 384,
    ) -> None:

        if (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions <= 0
        ):
            raise ValueError(
                "dimensions must be a positive integer"
            )

        self.dimensions = dimensions

    def embed(
        self,
        text: str,
    ) -> List[float]:

        vector = [
            0.0
        ] * self.dimensions

        tokens = TOKEN_PATTERN.findall(
            text.lower()
        )

        for token in tokens:

            digest = hashlib.blake2b(
                token.encode("utf-8"),
                digest_size=16,
            ).digest()

            # Independent portions of the digest
            # determine bucket and sign.
            bucket_hash = int.from_bytes(
                digest[:8],
                "big",
            )

            sign_hash = int.from_bytes(
                digest[8:],
                "big",
            )

            index = (
                bucket_hash % self.dimensions
            )

            sign = (
                1.0
                if sign_hash & 1
                else -1.0
            )

            vector[index] += sign

        norm = math.sqrt(
            sum(
                value * value
                for value in vector
            )
        )

        if norm == 0:
            return vector

        return [
            value / norm
            for value in vector
        ]


class SentenceTransformerEmbedder(Embedder):
    """Semantic embeddings using Sentence Transformers."""

    def __init__(
        self,
        model_name: str = (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
    ) -> None:

        try:
            from sentence_transformers import (
                SentenceTransformer,
            )

        except ImportError as exc:

            raise RuntimeError(
                "Semantic embeddings require: "
                'pip install -e ".[semantic]"'
            ) from exc

        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name
        )

    def embed(
        self,
        text: str,
    ) -> List[float]:

        vector = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return vector.tolist()

    def embed_many(
        self,
        texts: List[str],
    ) -> List[List[float]]:
        """Encode multiple documents in a batch."""

        if not texts:
            return []

        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return vectors.tolist()
