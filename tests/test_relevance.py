
"""Regression tests for extractive answer relevance."""

from fairtrust_rag.generation import ExtractiveAnswerGenerator
from fairtrust_rag.models import Chunk, SearchResult


def create_evidence(text, chunk_id="chunk_1"):

    return SearchResult(
        Chunk(
            chunk_id,
            f"doc_{chunk_id}",
            text,
            "test.txt",
        ),
        0.90,
    )


def test_irrelevant_sentences_are_removed():

    generator = ExtractiveAnswerGenerator()

    evidence = [
        create_evidence(
            "Natural Language Processing is a branch "
            "of artificial intelligence. "
            "Retrieval-Augmented Generation combines "
            "retrieval with language generation."
        )
    ]

    result = generator.generate(
        "What is Natural Language Processing?",
        evidence,
    )

    assert "Natural Language Processing" in result.text

    assert (
        "Retrieval-Augmented Generation"
        not in result.text
    )

    assert result.citations == ["chunk_1"]


def test_unrelated_question_returns_empty_answer():

    generator = ExtractiveAnswerGenerator()

    evidence = [
        create_evidence(
            "Python is a programming language."
        )
    ]

    result = generator.generate(
        "Who won the 2018 FIFA World Cup?",
        evidence,
    )

    assert result.text == ""
    assert result.citations == []


def test_duplicate_sentences_are_removed():

    generator = ExtractiveAnswerGenerator()

    evidence = [
        create_evidence(
            "Python is a programming language.",
            "chunk_1",
        ),
        create_evidence(
            "Python is a programming language.",
            "chunk_2",
        ),
    ]

    result = generator.generate(
        "What is Python?",
        evidence,
    )

    assert (
        result.text.count(
            "Python is a programming language."
        ) == 1
    )

    assert result.citations == ["chunk_1"]


def test_maximum_sentence_limit():

    generator = ExtractiveAnswerGenerator(
        maximum_sentences=1,
    )

    evidence = [
        create_evidence(
            "Python is a programming language. "
            "Python is used for automation. "
            "Python supports machine learning."
        )
    ]

    result = generator.generate(
        "What is Python?",
        evidence,
    )

    assert result.text == (
        "Python is a programming language."
    )
