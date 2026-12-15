
"""Experimental sentence-aware document chunking."""

import re

from typing import Iterable, List

from .ingestion import normalize_text
from .models import Chunk, Document


SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+"
)


def sentence_spans(text):

    spans = []

    start = 0

    for boundary in SENTENCE_BOUNDARY.finditer(text):

        end = boundary.start()

        if end > start:
            spans.append((start, end))

        start = boundary.end()

    if start < len(text):
        spans.append((start, len(text)))

    return spans


def chunk_documents_by_sentence(
    documents: Iterable[Document],
    chunk_size: int,
    overlap: int,
) -> List[Chunk]:

    if (
        type(chunk_size) is not int
        or chunk_size <= 0
    ):
        raise ValueError(
            "chunk_size must be a positive integer"
        )

    if (
        type(overlap) is not int
        or not 0 <= overlap < chunk_size
    ):
        raise ValueError("Invalid overlap")

    chunks = []

    for document in documents:

        text = normalize_text(document.text)

        spans = sentence_spans(text)

        start = 0

        chunk_index = 0

        while start < len(spans):

            end = start + 1

            # Extend the chunk using complete sentences.
            while end < len(spans):

                proposed_length = (
                    spans[end][1]
                    - spans[start][0]
                )

                if proposed_length > chunk_size:
                    break

                end += 1

            char_start = spans[start][0]

            char_end = spans[end - 1][1]

            chunk_text = text[
                char_start:char_end
            ]

            chunks.append(
                Chunk(
                    chunk_id=(
                        f"{document.document_id}"
                        f"_sent_chunk_{chunk_index:04d}"
                    ),
                    document_id=document.document_id,
                    text=chunk_text,
                    source=document.source,
                    metadata={
                        **document.metadata,
                        "char_start": str(char_start),
                        "char_end": str(char_end),
                        "chunking_strategy": (
                            "sentence_aware_v1"
                        ),
                        "sentence_count": str(end - start),
                    },
                )
            )

            chunk_index += 1

            if end >= len(spans):
                break

            next_start = end

            # Overlap whole sentences, never fragments.
            while (
                overlap > 0
                and next_start > start + 1
            ):

                proposed_overlap = (
                    char_end
                    - spans[next_start - 1][0]
                )

                proposed_next_length = (
                    spans[end][1]
                    - spans[next_start - 1][0]
                )

                if (
                    proposed_overlap > overlap
                    or proposed_next_length > chunk_size
                ):
                    break

                next_start -= 1

            start = next_start

    return chunks
