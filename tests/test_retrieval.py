
"""Regression tests for validated vector index persistence."""

import json

import pytest

from fairtrust_rag.embeddings import HashingEmbedder
from fairtrust_rag.models import Chunk
from fairtrust_rag.retrieval import InMemoryVectorStore


def create_store(dimensions=384):

    store = InMemoryVectorStore(
        HashingEmbedder(dimensions)
    )

    store.add([
        Chunk(
            "chunk_1",
            "doc_1",
            "Python is a programming language.",
            "python.txt",
        )
    ])

    return store


def test_versioned_index_round_trip(tmp_path):

    store = create_store()

    path = tmp_path / "index.json"

    store.save(path)

    payload = json.loads(path.read_text())

    assert payload["index_version"] == 1
    assert payload["record_count"] == 1
    assert payload["embedding"]["dimensions"] == 384

    restored = InMemoryVectorStore(
        HashingEmbedder(384)
    )

    assert restored.load(path) == 1

    original = store.search("Python")
    recovered = restored.search("Python")

    assert recovered[0].chunk.chunk_id == "chunk_1"

    assert recovered[0].score == pytest.approx(
        original[0].score
    )


def test_incompatible_embedding_model_is_rejected(tmp_path):

    class DifferentEmbedder(HashingEmbedder):
        pass

    store = create_store()

    path = tmp_path / "index.json"

    store.save(path)

    restored = InMemoryVectorStore(
        DifferentEmbedder(384)
    )

    with pytest.raises(ValueError, match="compatibility"):
        restored.load(path)


def test_incompatible_dimensions_are_rejected(tmp_path):

    store = create_store(384)

    path = tmp_path / "index.json"

    store.save(path)

    restored = InMemoryVectorStore(
        HashingEmbedder(768)
    )

    with pytest.raises(ValueError, match="compatibility"):
        restored.load(path)


@pytest.mark.parametrize(
    "invalid_vector",
    [
        [0.1, 0.2],
        [float("nan")] * 384,
    ],
)
def test_invalid_vectors_are_rejected(
    tmp_path,
    invalid_vector,
):

    store = create_store()

    path = tmp_path / "index.json"

    store.save(path)

    payload = json.loads(path.read_text())

    payload["records"][0]["vector"] = invalid_vector

    path.write_text(json.dumps(payload))

    restored = InMemoryVectorStore(
        HashingEmbedder(384)
    )

    with pytest.raises(ValueError):
        restored.load(path)


def test_modified_text_is_detected(tmp_path):

    store = create_store()

    path = tmp_path / "index.json"

    store.save(path)

    payload = json.loads(path.read_text())

    payload["records"][0]["chunk"]["text"] = (
        "Modified document text."
    )

    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="checksum"):
        store.load(path)


def test_legacy_index_is_rejected(tmp_path):

    path = tmp_path / "legacy.json"

    path.write_text("[]")

    store = create_store()

    with pytest.raises(ValueError, match="legacy"):
        store.load(path)


def test_failed_load_preserves_existing_index(tmp_path):

    store = create_store()

    path = tmp_path / "corrupted.json"

    path.write_text("{invalid JSON")

    with pytest.raises(ValueError):
        store.load(path)

    assert len(store) == 1

    result = store.search("Python")

    assert result[0].chunk.chunk_id == "chunk_1"


def test_duplicate_chunk_ids_are_rejected():

    store = create_store()

    duplicate = Chunk(
        "chunk_1",
        "doc_2",
        "Duplicate chunk.",
        "duplicate.txt",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        store.add([duplicate])

    assert len(store) == 1


def test_empty_index_can_be_saved_and_loaded(tmp_path):

    store = InMemoryVectorStore(
        HashingEmbedder(384)
    )

    path = tmp_path / "empty.json"

    store.save(path)

    restored = InMemoryVectorStore(
        HashingEmbedder(384)
    )

    assert restored.load(path) == 0
    assert restored.search("Python") == []

 