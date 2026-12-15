
from fairtrust_rag.generation import ExtractiveAnswerGenerator
from fairtrust_rag.models import Chunk, SearchResult


def test_extractive_generator_preserves_citations():

    evidence = [
        SearchResult(
            Chunk(
                "chunk_1",
                "doc_1",
                "Rain falls from clouds.",
                "weather.txt",
            ),
            0.95,
        ),
        SearchResult(
            Chunk(
                "chunk_2",
                "doc_2",
                "Python is a programming language.",
                "python.txt",
            ),
            0.90,
        ),
        SearchResult(
            Chunk(
                "chunk_3",
                "doc_3",
                "Python is used for automation.",
                "automation.txt",
            ),
            0.85,
        ),
    ]

    generator = ExtractiveAnswerGenerator()

    result = generator.generate(
        "What is Python?",
        evidence,
    )

    assert "chunk_2" in result.citations
    assert "chunk_3" in result.citations
    assert "chunk_1" not in result.citations


def test_extractive_generator_handles_empty_evidence():

    generator = ExtractiveAnswerGenerator()

    result = generator.generate(
        "What is Python?",
        [],
    )

    assert result.text == ""
    assert result.citations == []


def test_extractive_generator_deduplicates_citations():

    evidence = [
        SearchResult(
            Chunk(
                "chunk_1",
                "doc_1",
                "Python is a programming language. "
                "Python is used for automation.",
                "python.txt",
            ),
            0.90,
        ),
    ]

    generator = ExtractiveAnswerGenerator()

    result = generator.generate(
        "What is Python?",
        evidence,
    )

    assert result.citations == ["chunk_1"]
