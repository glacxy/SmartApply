import math
from collections.abc import Sequence

from app.services.embedding_service import (
    EMBEDDING_DIMENSIONS,
    EmbeddingError,
    generate_embedding,
)
from app.rag_config import MAX_RAG_QUESTION_LENGTH


class QueryEmbeddingError(ValueError):
    pass


def generate_query_embedding(question: str) -> list[float]:
    if not isinstance(question, str) or not question.strip():
        raise QueryEmbeddingError("Question must be a non-empty string.")
    normalized_question = question.strip()
    if len(normalized_question) > MAX_RAG_QUESTION_LENGTH:
        raise QueryEmbeddingError(
            "Question must not exceed {} characters.".format(
                MAX_RAG_QUESTION_LENGTH
            )
        )

    try:
        raw_embedding = generate_embedding(normalized_question)
    except EmbeddingError as exc:
        raise QueryEmbeddingError(
            "Could not generate an embedding for the question."
        ) from exc

    if hasattr(raw_embedding, "tolist"):
        raw_embedding = raw_embedding.tolist()
    if not isinstance(raw_embedding, Sequence) or isinstance(
        raw_embedding, (str, bytes)
    ):
        raise QueryEmbeddingError("The query embedding is not a numeric vector.")
    try:
        embedding = [float(value) for value in raw_embedding]
    except (TypeError, ValueError, OverflowError) as exc:
        raise QueryEmbeddingError(
            "The query embedding is not a numeric vector."
        ) from exc
    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise QueryEmbeddingError(
            "The query embedding must have {} dimensions; received {}.".format(
                EMBEDDING_DIMENSIONS,
                len(embedding),
            )
        )
    if not all(math.isfinite(value) for value in embedding):
        raise QueryEmbeddingError(
            "The query embedding contains non-finite values."
        )
    return embedding
