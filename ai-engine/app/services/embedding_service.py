import os
from functools import lru_cache
from typing import Iterable


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384


class EmbeddingError(RuntimeError):
    pass


def get_embedding_model_name() -> str:
    model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL_NAME).strip()
    if not model_name:
        raise EmbeddingError("The embedding model name is empty.")
    return model_name


@lru_cache(maxsize=1)
def get_embedding_model():
    model_name = get_embedding_model_name()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "sentence-transformers is not installed."
        ) from exc

    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise EmbeddingError(
            f"Could not load embedding model '{model_name}'."
        ) from exc


def generate_embeddings(texts: Iterable[str]) -> list[list[float]]:
    prepared_texts = [
        text.strip()
        for text in texts
        if isinstance(text, str) and text.strip()
    ]
    if not prepared_texts:
        raise EmbeddingError("No valid text was provided for embedding.")
    if len(prepared_texts) == 1:
        return [generate_embedding(prepared_texts[0])]

    model = get_embedding_model()
    try:
        vectors = model.encode(
            prepared_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise EmbeddingError("Embedding generation failed.") from exc

    embeddings = vectors.tolist()
    if not embeddings or not embeddings[0]:
        raise EmbeddingError("The model returned an empty embedding.")
    dimensions = len(embeddings[0])
    if any(len(vector) != dimensions for vector in embeddings):
        raise EmbeddingError("Embedding dimensions are inconsistent.")
    return embeddings


def generate_embedding(text: str) -> list[float]:
    if not isinstance(text, str) or not text.strip():
        raise EmbeddingError("Cannot generate an embedding from empty text.")

    model = get_embedding_model()
    try:
        vector = model.encode(
            text.strip(),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise EmbeddingError("Embedding generation failed.") from exc

    embedding = vector.tolist()
    if not embedding:
        raise EmbeddingError("The model returned an empty embedding.")
    return embedding
