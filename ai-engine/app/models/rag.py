from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.rag_config import (
    DEFAULT_RAG_TOP_K,
    MAX_RAG_FILTER_LENGTH,
    MAX_RAG_QUESTION_LENGTH,
    MAX_RAG_TOP_K,
)


class RAGAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_RAG_QUESTION_LENGTH,
        description="Question to answer using indexed resume and job documents",
    )
    candidate_id: str | None = Field(
        default=None,
        max_length=MAX_RAG_FILTER_LENGTH,
    )
    job_id: str | None = Field(
        default=None,
        max_length=MAX_RAG_FILTER_LENGTH,
    )
    source_type: Literal["resume", "job"] | None = None
    top_k: int = Field(default=DEFAULT_RAG_TOP_K, ge=1, le=MAX_RAG_TOP_K)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Question must not be blank.")
        return normalized

    @field_validator("candidate_id", "job_id")
    @classmethod
    def optional_filter_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("Optional identifiers must not be blank.")
        return normalized


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str | None = None
    chunk_text: str
    metadata: dict[str, Any]
    distance: float
    similarity: float


class SourceReference(BaseModel):
    chunk_id: str
    document_id: str | None = None
    source_type: str | None = None
    candidate_id: str | None = None
    job_id: str | None = None
    title: str | None = None


class RAGResponse(BaseModel):
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    source_references: list[SourceReference]
    provider: str | None = None
    model: str | None = None
    generation_status: Literal["generated", "skipped_no_context"]
    retrieval_metadata: dict[str, Any]
