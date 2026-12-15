
"""Regression tests for core stabilisation."""

import math

from unittest.mock import Mock

import pytest

from fairtrust_rag.config import Settings
from fairtrust_rag.embeddings import HashingEmbedder
from fairtrust_rag.generation import ExtractiveAnswerGenerator
from fairtrust_rag.ingestion import (
    chunk_documents,
    load_documents,
)
from fairtrust_rag.models import (
    Chunk,
    Document,
    GeneratedAnswer,
    SearchResult,
)
from fairtrust_rag.pipeline import FairTrustRAG
from fairtrust_rag.verification import (
    NLIEvidenceVerifier,
)


def evidence(chunk_id, text, score=0.95):

    return SearchResult(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id=f"doc_{chunk_id}",
            text=text,
            source=f"{chunk_id}.txt",
        ),
        score=score,
    )


def test_irrelevant_generation_is_empty():

    generator = ExtractiveAnswerGenerator()

    result = generator.generate(
        "Who won the FIFA World Cup?",
        [
            evidence(
                "a",
                "Python is a programming language.",
            )
        ],
    )

    assert result.text == ""
    assert result.citations == []


def test_exact_duplicate_sentences_removed():

    generator = ExtractiveAnswerGenerator()

    sentence = "Python is a programming language."

    result = generator.generate(
        "What is Python?",
        [
            evidence("a", sentence),
            evidence("b", sentence),
        ],
    )

    assert result.text == sentence
    assert len(result.citations) == 1


def test_claim_citations_preserved():

    generator = ExtractiveAnswerGenerator()

    result = generator.generate(
        "What is Python?",
        [
            evidence(
                "a",
                "Python is a programming language.",
            ),
            evidence(
                "b",
                "Python is used for automation.",
            ),
        ],
    )

    assert result.claim_citations == [
        ["a"],
        ["b"],
    ]


def test_chunking_does_not_skip_content():

    text = (
        "alpha beta gamma delta "
        "epsilon zeta eta theta "
        "iota kappa lambda"
    )

    document = Document(
        "doc",
        text,
        "source.txt",
    )

    chunks = chunk_documents(
        [document],
        chunk_size=12,
        overlap=2,
    )

    covered = set()

    for chunk in chunks:

        start = int(
            chunk.metadata["char_start"]
        )

        end = int(
            chunk.metadata["char_end"]
        )

        covered.update(
            range(start, end)
        )

    for index, character in enumerate(text):

        if not character.isspace():
            assert index in covered


def test_long_word_chunking_terminates():

    document = Document(
        "doc",
        "a" * 100,
        "source.txt",
    )

    chunks = chunk_documents(
        [document],
        chunk_size=10,
        overlap=2,
    )

    assert chunks

    assert all(
        len(chunk.text) <= 10
        for chunk in chunks
    )

    assert int(
        chunks[-1].metadata["char_end"]
    ) == 100


@pytest.mark.parametrize(
    "size,overlap",
    [
        (0, 0),
        (10, 10),
        (10, -1),
        (-5, 0),
    ],
)
def test_invalid_chunk_parameters(
    size,
    overlap,
):

    with pytest.raises(ValueError):

        chunk_documents(
            [],
            size,
            overlap,
        )


def test_document_ids_are_reproducible(tmp_path):

    first = tmp_path / "first"
    second = tmp_path / "second"

    first.mkdir()
    second.mkdir()

    for directory in [first, second]:

        (directory / "facts.txt").write_text(
            "Python is a programming language.",
            encoding="utf-8",
        )

    document_a = load_documents(first)[0]
    document_b = load_documents(second)[0]

    assert (
        document_a.document_id
        == document_b.document_id
    )


def test_hashing_is_deterministic():

    embedder = HashingEmbedder(384)

    assert (
        embedder.embed("machine learning")
        == embedder.embed("machine learning")
    )


def test_hashing_vectors_are_normalized():

    embedder = HashingEmbedder(384)

    vector = embedder.embed(
        "artificial intelligence"
    )

    norm = math.sqrt(
        sum(
            value * value
            for value in vector
        )
    )

    assert norm == pytest.approx(1.0)


def test_empty_embedding():

    embedder = HashingEmbedder(384)

    assert embedder.embed("") == [
        0.0
    ] * 384


def test_batch_hashing():

    embedder = HashingEmbedder(384)

    texts = ["Python", "Machine learning"]

    assert embedder.embed_many(texts) == [
        embedder.embed(text)
        for text in texts
    ]


def test_invalid_embedding_dimensions():

    with pytest.raises(ValueError):
        HashingEmbedder(0)


def create_pipeline():

    return FairTrustRAG(
        Settings(
            embedding_provider="hashing",
            verification_provider="lexical",
            minimum_claim_support=1.0,
            minimum_retrieval_score=0.50,
            retrieval_retry_enabled=False,
            conflict_detection_enabled=False,
            citation_verification_enabled=True,
        )
    )


def test_correct_claim_attribution_is_accepted():

    pipeline = create_pipeline()

    retrieved = [
        evidence(
            "a",
            "Python is a programming language.",
        ),
        evidence(
            "b",
            "Paris is in France.",
        ),
    ]

    pipeline.retriever.search = Mock(
        return_value=retrieved
    )

    pipeline.generator.generate = Mock(
        return_value=GeneratedAnswer(
            text=(
                "Python is a programming language. "
                "Paris is in France."
            ),
            citations=["a", "b"],
            claim_citations=[
                ["a"],
                ["b"],
            ],
        )
    )

    report = pipeline.ask(
        "What are the facts?"
    )

    assert report.decision == "answer"
    assert report.citation_precision == 1.0
    assert report.citation_coverage == 1.0


def test_swapped_citations_are_rejected():

    pipeline = create_pipeline()

    pipeline.retriever.search = Mock(
        return_value=[
            evidence(
                "a",
                "Python is a programming language.",
            ),
            evidence(
                "b",
                "Paris is in France.",
            ),
        ]
    )

    pipeline.generator.generate = Mock(
        return_value=GeneratedAnswer(
            text=(
                "Python is a programming language. "
                "Paris is in France."
            ),
            citations=["a", "b"],
            claim_citations=[
                ["b"],
                ["a"],
            ],
        )
    )

    report = pipeline.ask(
        "What are the facts?"
    )

    assert report.decision == "abstain"
    assert report.risk_score == 1.0


def test_unknown_citation_is_rejected():

    pipeline = create_pipeline()

    pipeline.retriever.search = Mock(
        return_value=[
            evidence(
                "a",
                "Python is a programming language.",
            )
        ]
    )

    pipeline.generator.generate = Mock(
        return_value=GeneratedAnswer(
            text="Python is a programming language.",
            citations=["a"],
            claim_citations=[
                ["a", "unknown"],
            ],
        )
    )

    report = pipeline.ask(
        "What is Python?"
    )

    assert report.decision == "abstain"


def test_missing_claim_citation_is_rejected():

    pipeline = create_pipeline()

    pipeline.retriever.search = Mock(
        return_value=[
            evidence(
                "a",
                "Python is a programming language.",
            ),
            evidence(
                "b",
                "Paris is in France.",
            ),
        ]
    )

    pipeline.generator.generate = Mock(
        return_value=GeneratedAnswer(
            text=(
                "Python is a programming language. "
                "Paris is in France."
            ),
            citations=["a"],
            claim_citations=[
                ["a"],
                [],
            ],
        )
    )

    report = pipeline.ask(
        "What are the facts?"
    )

    assert report.decision == "abstain"
    assert report.citation_coverage == 0.5


def test_ambiguous_legacy_citations_are_rejected():

    pipeline = create_pipeline()

    pipeline.retriever.search = Mock(
        return_value=[
            evidence(
                "a",
                "Python is a programming language.",
            ),
            evidence(
                "b",
                "Paris is in France.",
            ),
        ]
    )

    pipeline.generator.generate = Mock(
        return_value=GeneratedAnswer(
            text=(
                "Python is a programming language. "
                "Paris is in France."
            ),
            citations=["a", "b"],
        )
    )

    report = pipeline.ask(
        "What are the facts?"
    )

    assert report.decision == "abstain"


@pytest.mark.parametrize(
    "scores",
    [
        [float("nan"), 1.0, 0.0],
        [float("inf"), 1.0, 0.0],
        [1.0, 2.0],
        [],
    ],
)
def test_invalid_nli_predictions(scores):

    model = Mock()

    model.predict.return_value = [
        scores
    ]

    verifier = NLIEvidenceVerifier(
        cross_encoder=model
    )

    results = verifier.verify(
        ["Python is a programming language."],
        [
            evidence(
                "a",
                "Python is a programming language.",
            )
        ],
    )

    assert (
        results[0].status
        == "insufficient_evidence"
    )
