from collections.abc import Iterable, Mapping

import numpy as np

from app.services.chunking_service import DocumentChunk
from app.services.embedding_service import (
    EMBEDDING_DIMENSIONS,
    EmbeddingError,
    generate_embeddings,
)


class ChunkEmbeddingError(RuntimeError):
    pass


def _chunk_text(chunk: DocumentChunk | Mapping[str, object], index: int) -> str:
    if isinstance(chunk, DocumentChunk):
        text = chunk.chunk_text
    elif isinstance(chunk, Mapping):
        text = chunk.get("chunk_text")
    else:
        raise ChunkEmbeddingError(
            "Chunk at index {} must be a DocumentChunk or mapping.".format(index)
        )
    if not isinstance(text, str) or not text.strip():
        raise ChunkEmbeddingError(
            "Chunk at index {} has empty or invalid chunk_text.".format(index)
        )
    return text


def generate_chunk_embeddings(
    chunks: Iterable[DocumentChunk | Mapping[str, object]],
) -> np.ndarray:
    chunk_list = list(chunks)
    if not chunk_list:
        return np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32)

    texts = [
        _chunk_text(chunk, index)
        for index, chunk in enumerate(chunk_list)
    ]
    try:
        generated = generate_embeddings(texts)
    except EmbeddingError as exc:
        raise ChunkEmbeddingError(
            "Could not generate embeddings for text chunks."
        ) from exc

    try:
        embeddings = np.asarray(generated, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ChunkEmbeddingError(
            "The embedding service returned non-numeric vectors."
        ) from exc

    expected_shape = (len(chunk_list), EMBEDDING_DIMENSIONS)
    if embeddings.shape != expected_shape:
        raise ChunkEmbeddingError(
            "Embedding shape {} does not match {} chunks and {} dimensions.".format(
                embeddings.shape,
                len(chunk_list),
                EMBEDDING_DIMENSIONS,
            )
        )
    if not np.isfinite(embeddings).all():
        raise ChunkEmbeddingError(
            "Embedding service returned non-finite vector values."
        )
    return embeddings
