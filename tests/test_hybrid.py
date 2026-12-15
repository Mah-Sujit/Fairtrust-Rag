
"""Regression tests for hybrid retrieval integration."""

from unittest.mock import Mock

import pytest

from fairtrust_rag.config import Settings
from fairtrust_rag.embeddings import HashingEmbedder
from fairtrust_rag.hybrid import HybridRetriever
from fairtrust_rag.models import Chunk, SearchResult
from fairtrust_rag.pipeline import FairTrustRAG
from fairtrust_rag.retrieval import InMemoryVectorStore


def create_chunk(chunk_id, text):
    """Create a document chunk for testing."""

    return Chunk(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        text=text,
        source=f"{chunk_id}.txt",
    )


def create_store():
    """Create a deterministic test vector store."""

    store = InMemoryVectorStore(
        HashingEmbedder(384)
    )

    store.add([
        create_chunk(
            "python",
            "Python is a programming language.",
        ),
        create_chunk(
            "science",
            "Water freezes at zero degrees Celsius.",
        ),
    ])

    return store


def test_hybrid_retrieval():
    """Hybrid retrieval should rank relevant evidence first."""

    store = create_store()

    retriever = HybridRetriever(store)

    results = retriever.search("Python")

    assert len(results) > 0

    assert results[0].chunk.chunk_id == "python"

    assert results[0].rrf_score is not None

    assert results[0].bm25_score is not None

    assert results[0].bm25_score > 0


def test_semantic_scores_are_preserved():
    """Fusion must not overwrite semantic similarity."""

    store = create_store()

    retriever = HybridRetriever(store)

    original = {
        result.chunk.chunk_id: result.score

        for result in store.search("Python")
    }

    results = retriever.search("Python")

    assert results

    for result in results:

        assert result.score == pytest.approx(
            original[result.chunk.chunk_id]
        )


def test_semantic_mode():
    """Semantic mode must preserve baseline retrieval."""

    store = create_store()

    retriever = HybridRetriever(
        store,
        mode="semantic",
    )

    assert retriever.search("Python") == (
        store.search("Python")
    )


def test_bm25_mode():
    """BM25 mode should retrieve matching lexical evidence."""

    store = create_store()

    retriever = HybridRetriever(
        store,
        mode="bm25",
    )

    results = retriever.search("Python")

    assert len(results) == 1

    assert results[0].chunk.chunk_id == "python"

    assert results[0].bm25_score > 0

    assert results[0].rrf_score is None


def test_empty_index():
    """An empty index must return no retrieved evidence."""

    store = InMemoryVectorStore(
        HashingEmbedder(384)
    )

    retriever = HybridRetriever(store)

    assert retriever.search("Python") == []


def test_lexical_index_synchronizes_after_add():
    """BM25 must reflect newly added document chunks."""

    store = create_store()

    retriever = HybridRetriever(
        store,
        mode="bm25",
    )

    assert retriever.search("quantum") == []

    store.add([
        create_chunk(
            "quantum",
            "Quantum computing uses qubits.",
        )
    ])

    results = retriever.search("quantum")

    assert len(results) > 0

    assert results[0].chunk.chunk_id == "quantum"


def test_hybrid_retrieval_after_index_load(tmp_path):
    """Hybrid retrieval must work with restored indexes."""

    store = create_store()

    path = tmp_path / "index.json"

    store.save(path)

    restored = InMemoryVectorStore(
        HashingEmbedder(384)
    )

    retriever = HybridRetriever(restored)

    restored.load(path)

    results = retriever.search("Python")

    assert len(results) > 0

    assert results[0].chunk.chunk_id == "python"

    assert results[0].bm25_score is not None

    assert results[0].rrf_score is not None


def test_retry_results_are_deduplicated():
    """Multiple retrieval attempts must not duplicate chunks."""

    retriever = HybridRetriever(
        create_store()
    )

    results = retriever.search_many([
        "Python",
        "Python programming",
    ])

    ids = [
        result.chunk.chunk_id
        for result in results
    ]

    assert len(ids) == len(set(ids))

    assert "python" in ids


def test_empty_lexical_ranking_falls_back_to_semantic():
    """Hybrid retrieval must support semantic-only matches."""

    store = create_store()

    retriever = HybridRetriever(store)

    retriever.bm25_index.search = Mock(
        return_value=[]
    )

    results = retriever.search("Python")

    assert len(results) > 0

    assert results[0].chunk.chunk_id == "python"

    assert results[0].bm25_score is None

    assert results[0].rrf_score == pytest.approx(
        1 / 61
    )


def test_pipeline_uses_best_semantic_score():
    """The safety gate must be independent of ranking order."""

    settings = Settings(
        retrieval_mode="hybrid",
        embedding_provider="hashing",
        verification_provider="lexical",
        minimum_retrieval_score=0.50,
        minimum_claim_support=0.18,
        conflict_detection_enabled=False,
        retrieval_retry_enabled=False,
    )

    pipeline = FairTrustRAG(settings)

    pipeline.retriever.search = Mock(
        return_value=[
            SearchResult(
                chunk=create_chunk(
                    "science",
                    "Water freezes at zero degrees Celsius.",
                ),
                score=0.10,
                bm25_score=2.0,
                rrf_score=0.032,
            ),
            SearchResult(
                chunk=create_chunk(
                    "python",
                    "Python is a programming language.",
                ),
                score=0.95,
                bm25_score=1.0,
                rrf_score=0.030,
            ),
        ]
    )

    report = pipeline.ask("What is Python?")

    assert report.decision == "answer"

    assert report.risk_score == pytest.approx(0.0)

    assert report.citations == ["python"]

    output = report.to_dict()

    assert output["retrieved"][0]["rrf_score"] == (
        0.032
    )

    assert output["retrieved"][1]["score"] == (
        0.95
    )


def test_rrf_cannot_override_safety_gate():
    """High ranking scores cannot override low relevance."""

    settings = Settings(
        retrieval_mode="hybrid",
        minimum_retrieval_score=0.50,
        retrieval_retry_enabled=False,
    )

    pipeline = FairTrustRAG(settings)

    pipeline.retriever.search = Mock(
        return_value=[
            SearchResult(
                chunk=create_chunk(
                    "python",
                    "Python is a programming language.",
                ),
                score=0.05,
                bm25_score=10.0,
                rrf_score=0.032,
            )
        ]
    )

    pipeline.generator.generate = Mock()

    report = pipeline.ask("What is Python?")

    assert report.decision == "abstain"

    assert report.risk_score == 1.0

    assert report.answer is None

    assert report.citations == []

    pipeline.generator.generate.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"retrieval_mode": "unknown"},
        {"hybrid_candidate_k": 0},
        {"rrf_k": 0},
    ],
)
def test_invalid_retrieval_settings(kwargs):
    """Invalid retrieval parameters must be rejected."""

    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_empty_query():
    """Empty retrieval queries must return no results."""

    retriever = HybridRetriever(
        create_store()
    )

    assert retriever.search("") == []

    assert retriever.search("   ") == []


def test_top_k_limit():
    """Hybrid retrieval must respect the requested limit."""

    retriever = HybridRetriever(
        create_store()
    )

    results = retriever.search(
        "Python programming",
        top_k=1,
    )

    assert len(results) == 1


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5],
)
def test_invalid_top_k(top_k):
    """Reject invalid retrieval result limits."""

    retriever = HybridRetriever(
        create_store()
    )

    with pytest.raises(ValueError):

        retriever.search(
            "Python",
            top_k=top_k,
        )


def test_empty_retry_queries():
    """An empty retry sequence must return no evidence."""

    retriever = HybridRetriever(
        create_store()
    )

    assert retriever.search_many([]) == []
