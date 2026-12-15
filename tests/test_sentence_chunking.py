
"""Tests for sentence-aware chunking."""

import pytest

from fairtrust_rag.models import Document
from fairtrust_rag.sentence_chunking import (
    chunk_documents_by_sentence,
)


def test_preserves_complete_sentences():

    document = Document(
        "d1",
        "Paris is in France. Berlin is in Germany.",
        "example.txt",
    )

    chunks = chunk_documents_by_sentence(
        [document], 25, 5
    )

    assert [chunk.text for chunk in chunks] == [
        "Paris is in France.",
        "Berlin is in Germany.",
    ]


def test_preserves_long_sentence():

    text = "This is a complete but unusually long sentence."

    document = Document(
        "d1", text, "example.txt"
    )

    chunks = chunk_documents_by_sentence(
        [document], 15, 2
    )

    assert len(chunks) == 1
    assert chunks[0].text == text


def test_preserves_provenance():

    document = Document(
        "d1",
        "First sentence. Second sentence.",
        "example.txt",
        {"dataset": "test"},
    )

    chunks = chunk_documents_by_sentence(
        [document], 18, 0
    )

    for chunk in chunks:

        assert chunk.document_id == "d1"

        assert chunk.source == "example.txt"

        assert chunk.metadata["dataset"] == "test"

        start = int(chunk.metadata["char_start"])
        end = int(chunk.metadata["char_end"])

        assert document.text[start:end] == chunk.text


def test_empty_document():

    document = Document(
        "d1", "   ", "empty.txt"
    )

    assert chunk_documents_by_sentence(
        [document], 50, 5
    ) == []


@pytest.mark.parametrize(
    "size, overlap",
    [(0, 0), (10, 10), (10, -1)],
)
def test_invalid_configuration(size, overlap):

    with pytest.raises(ValueError):

        chunk_documents_by_sentence(
            [], size, overlap
        )


def test_overlapping_complete_sentences():

    document = Document(
        "d1",
        "Alpha. Bravo. Charlie.",
        "example.txt",
    )

    chunks = chunk_documents_by_sentence(
        [document], 15, 7
    )

    assert [chunk.text for chunk in chunks] == [
        "Alpha. Bravo.",
        "Bravo. Charlie.",
    ]
