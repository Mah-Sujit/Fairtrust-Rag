
"""Reliable document ingestion and overlapping text chunking."""

import hashlib
import re

from pathlib import Path
from typing import Iterable, List, Union

from .models import Chunk, Document


SUPPORTED_SUFFIXES = {".txt", ".md"}


def normalize_text(text: str) -> str:
    """Normalize whitespace consistently."""

    return re.sub(r"\s+", " ", text).strip()


def generate_document_id(
    relative_path: str,
    text: str,
) -> str:
    """Generate a reproducible document identifier."""

    content = (
        relative_path + "\0" + text
    ).encode("utf-8")

    return hashlib.sha256(
        content
    ).hexdigest()[:24]


def load_documents(
    path: Union[str, Path],
) -> List[Document]:
    """Load supported text documents."""

    root = Path(path)

    if not root.exists():
        raise FileNotFoundError(
            f"Document path not found: {root}"
        )

    if root.is_file():

        files = [root]
        base = root.parent

    else:

        base = root

        files = sorted(
            item
            for item in root.rglob("*")
            if item.is_file()
            and item.suffix.lower() in SUPPORTED_SUFFIXES
        )

    documents = []

    for file_path in files:

        if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        text = normalize_text(
            file_path.read_text(encoding="utf-8")
        )

        if not text:
            continue

        relative_path = file_path.relative_to(
            base
        ).as_posix()

        document_id = generate_document_id(
            relative_path,
            text,
        )

        documents.append(
            Document(
                document_id=document_id,
                text=text,
                source=str(file_path),
                metadata={
                    "filename": file_path.name,
                    "relative_path": relative_path,
                },
            )
        )

    return documents


def chunk_documents(
    documents: Iterable[Document],
    chunk_size: int,
    overlap: int,
) -> List[Chunk]:
    """Create overlapping chunks without skipping text."""

    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError(
            "chunk_size must be a positive integer"
        )

    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or not 0 <= overlap < chunk_size
    ):
        raise ValueError(
            "overlap must be between 0 and chunk_size"
        )

    chunks = []

    for document in documents:

        text = normalize_text(
            document.text
        )

        if not text:
            continue

        start = 0
        index = 0

        while start < len(text):

            end = min(
                start + chunk_size,
                len(text),
            )

            # Prefer word boundaries when possible.
            if end < len(text):

                boundary = text.rfind(
                    " ",
                    start,
                    end,
                )

                # Avoid very short chunks and ensure
                # that the next iteration can advance.
                if boundary > start + overlap:
                    end = boundary

            raw_chunk = text[start:end]

            chunk_text = raw_chunk.strip()

            if chunk_text:

                actual_start = (
                    start
                    + len(raw_chunk)
                    - len(raw_chunk.lstrip())
                )

                actual_end = (
                    start
                    + len(raw_chunk.rstrip())
                )

                chunks.append(
                    Chunk(
                        chunk_id=(
                            f"{document.document_id}"
                            f"_chunk_{index:04d}"
                        ),
                        document_id=document.document_id,
                        text=chunk_text,
                        source=document.source,
                        metadata={
                            **document.metadata,
                            "char_start": str(actual_start),
                            "char_end": str(actual_end),
                        },
                    )
                )

                index += 1

            if end >= len(text):
                break

            # Continue from the previous chunk end,
            # preserving overlap without skipping text.
            start = max(
                start + 1,
                end - overlap,
            )

    return chunks
