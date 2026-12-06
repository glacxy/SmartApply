from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from app.services.query_embedding_service import generate_query_embedding
from app.services.vector_store_service import (
    COLLECTION_NAME,
    ChromaVectorStore,
)
from app.rag_config import DEFAULT_RAG_TOP_K, MAX_RAG_TOP_K


DEFAULT_TOP_K = DEFAULT_RAG_TOP_K
MAX_TOP_K = MAX_RAG_TOP_K
SourceType = Literal["resume", "job"]


class RetrievalValidationError(ValueError):
    pass


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[dict[str, Any]]
    metadata: dict[str, Any]


class SemanticRetriever:
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        query_embedder: Callable[[str], list[float]] = generate_query_embedding,
    ) -> None:
        self.vector_store = vector_store
        self.query_embedder = query_embedder

    def retrieve(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        source_type: SourceType | None = None,
        candidate_id: str | None = None,
        job_id: str | None = None,
    ) -> RetrievalResult:
        if not isinstance(question, str) or not question.strip():
            raise RetrievalValidationError("Question must not be empty.")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise RetrievalValidationError("top_k must be an integer.")
        if not 1 <= top_k <= MAX_TOP_K:
            raise RetrievalValidationError(
                "top_k must be between 1 and {}.".format(MAX_TOP_K)
            )
        if source_type is not None and source_type not in ("resume", "job"):
            raise RetrievalValidationError(
                "source_type must be 'resume' or 'job'."
            )

        filters: dict[str, str] = {}
        for name, value in (
            ("candidate_id", candidate_id),
            ("job_id", job_id),
        ):
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise RetrievalValidationError(
                        "{} must be a non-empty string when provided.".format(name)
                    )
                filters[name] = value.strip()
        if source_type is not None:
            filters["source_type"] = source_type

        where = (
            {"$and": [{key: {"$eq": value}} for key, value in filters.items()]}
            if len(filters) > 1
            else (
                {key: {"$eq": value} for key, value in filters.items()}
                if filters
                else None
            )
        )
        collection_count = self.vector_store.count()
        if collection_count:
            query_embedding = self.query_embedder(question.strip())
            chunks = self.vector_store.query_by_embedding(
                query_embedding,
                top_k=top_k,
                where=where,
            )
        else:
            chunks = []
        return RetrievalResult(
            chunks=chunks,
            metadata={
                "collection_name": COLLECTION_NAME,
                "collection_count": collection_count,
                "result_count": len(chunks),
                "top_k": top_k,
                "filters": filters,
                "distance_metric": "cosine",
            },
        )
