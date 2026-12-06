from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.job import Job
from app.models.matching import MatchAnalysisResponse
from app.models.resume import ResumeData


RAGIndexStatus = Literal["pending", "indexed", "failed"]


class ResumeRecordResponse(BaseModel):
    candidate_id: str
    filename: str
    uploaded_at: datetime
    rag_status: RAGIndexStatus
    resume: ResumeData


class ResumeUploadRecordResponse(ResumeRecordResponse):
    indexed_chunks: int = 0
    indexing_message: str | None = None


class JobRecordResponse(BaseModel):
    job_id: str
    job: Job
    created_at: datetime
    updated_at: datetime
    rag_status: RAGIndexStatus
    indexed_chunks: int = 0


class SavedJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(..., min_length=1, max_length=200)

    @field_validator("candidate_id")
    @classmethod
    def candidate_id_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("candidate_id must not be blank.")
        return normalized


class SavedJobResponse(BaseModel):
    candidate_id: str
    job_id: str
    saved_at: datetime
    job: Job
    rag_status: RAGIndexStatus


class MatchAnalysisHistoryItem(BaseModel):
    analysis_id: str
    analyzed_at: datetime
    analysis: MatchAnalysisResponse