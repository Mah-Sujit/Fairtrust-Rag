
"""Regression tests for BM25 lexical retrieval."""

import pytest

from fairtrust_rag.bm25 import BM25Index, tokenize
from fairtrust_rag.models import Chunk


def create_chunk(chunk_id, text):

    return Chunk(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        text=text,
        source=f"{chunk_id}.txt",
    )


def test_tokenization():

    assert tokenize(
        "Natural Language Processing!"
    ) == [
        "natural",
        "language",
        "processing",
    ]


def test_relevant_document_ranked_first():

    index = BM25Index([
        create_chunk(
            "python",
            "Python is a programming language.",
        ),
        create_chunk(
            "science",
            "Water freezes at zero degrees Celsius.",
        ),
    ])

    results = index.search(
        "Python programming"
    )

    assert results[0].chunk.chunk_id == "python"
    assert results[0].score > 0


def test_unrelated_query_returns_no_results():

    index = BM25Index([
        create_chunk(
            "python",
            "Python is a programming language.",
        )
    ])

    assert index.search(
        "FIFA football championship"
    ) == []


def test_empty_index():

    index = BM25Index()

    assert len(index) == 0
    assert index.search("Python") == []


def test_term_frequency_improves_ranking():

    index = BM25Index([
        create_chunk(
            "high",
            "python python python language",
        ),
        create_chunk(
            "low",
            "python java rust language",
        ),
    ])

    results = index.search("python")

    assert results[0].chunk.chunk_id == "high"
    assert results[0].score > results[1].score


def test_rare_terms_improve_ranking():

    index = BM25Index([
        create_chunk(
            "rare",
            "common quantum",
        ),
        create_chunk(
            "normal",
            "common language",
        ),
        create_chunk(
            "other",
            "common programming",
        ),
    ])

    results = index.search("common quantum")

    assert results[0].chunk.chunk_id == "rare"


def test_document_length_normalization():

    index = BM25Index([
        create_chunk(
            "short",
            "Python language",
        ),
        create_chunk(
            "long",
            "Python language with many additional words",
        ),
    ])

    results = index.search("Python")

    assert results[0].chunk.chunk_id == "short"


def test_top_k_limit():

    index = BM25Index([
        create_chunk("a", "Python programming"),
        create_chunk("b", "Python automation"),
        create_chunk("c", "Python development"),
    ])

    assert len(
        index.search("Python", top_k=2)
    ) == 2


def test_duplicate_chunk_ids_rejected():

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        BM25Index([
            create_chunk("a", "Python"),
            create_chunk("a", "Java"),
        ])


def test_index_can_be_rebuilt():

    index = BM25Index([
        create_chunk("python", "Python programming")
    ])

    index.build([
        create_chunk("java", "Java programming")
    ])

    assert index.search("Python") == []

    assert (
        index.search("Java")[0].chunk.chunk_id
        == "java"
    )


def test_empty_document_text():

    index = BM25Index([
        create_chunk("empty", "   ")
    ])

    assert index.search("Python") == []


@pytest.mark.parametrize(
    "k1,b",
    [
        (0.0, 0.75),
        (-1.0, 0.75),
        (1.5, -0.1),
        (1.5, 1.1),
    ],
)
def test_invalid_parameters(k1, b):

    with pytest.raises(ValueError):

        BM25Index(k1=k1, b=b)
