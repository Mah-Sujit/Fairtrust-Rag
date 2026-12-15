
"""Demonstrate BM25 and semantic rank fusion."""

from fairtrust_rag.config import Settings
from fairtrust_rag.ingestion import (
    load_documents,
    chunk_documents,
)
from fairtrust_rag.embeddings import (
    SentenceTransformerEmbedder,
)
from fairtrust_rag.retrieval import InMemoryVectorStore
from fairtrust_rag.bm25 import BM25Index
from fairtrust_rag.fusion import ReciprocalRankFusion


def main():

    settings = Settings()

    documents = load_documents(
        "data/documents"
    )

    chunks = chunk_documents(
        documents,
        settings.chunk_size,
        settings.chunk_overlap,
    )

    embedder = SentenceTransformerEmbedder(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    semantic_index = InMemoryVectorStore(
        embedder
    )

    semantic_index.add(chunks)

    bm25_index = BM25Index(chunks)

    fusion = ReciprocalRankFusion(
        k=60,
        top_k=3,
        weights=[1.0, 1.0],
    )

    questions = [
        "Natural Language Processing",
        "Retrieval-Augmented Generation",
        "FIFA World Cup",
    ]

    for question in questions:

        print("\n" + "=" * 70)

        print("QUESTION:", question)

        semantic_results = semantic_index.search(
            question,
            top_k=5,
        )

        lexical_results = bm25_index.search(
            question,
            top_k=5,
        )

        fused_results = fusion.fuse([
            semantic_results,
            lexical_results,
        ])

        print("\nSEMANTIC RETRIEVAL:")

        for rank, result in enumerate(
            semantic_results, start=1
        ):

            print(
                rank,
                result.chunk.source,
                round(result.score, 6),
            )

        print("\nBM25 RETRIEVAL:")

        for rank, result in enumerate(
            lexical_results, start=1
        ):

            print(
                rank,
                result.chunk.source,
                round(result.score, 6),
            )

        print("\nFUSED RETRIEVAL:")

        for rank, result in enumerate(
            fused_results, start=1
        ):

            print(
                rank,
                result.chunk.source,
                round(result.score, 6),
            )


if __name__ == "__main__":
    main()
