from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


ModelName = Literal["logistic_regression", "random_forest"]
MatchCategory = Literal["Good Match", "Poor Match"]
ExplanationStatus = Literal[
    "generated",
    "insufficient_evidence",
    "unavailable",
    "failed",
]


class MatchAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(..., min_length=1, max_length=200)
    job_id: str = Field(..., min_length=1, max_length=200)
    model_name: ModelName = "random_forest"

    @field_validator("candidate_id", "job_id")
    @classmethod
    def identifier_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Identifiers must not be blank.")
        return normalized


class MatchEvidence(BaseModel):
    chunk_id: str
    document_id: str | None = None
    source_type: Literal["resume", "job"]
    text: str
    similarity: float
    title: str | None = None


class MatchSourceReference(BaseModel):
    chunk_id: str
    document_id: str | None = None
    source_type: Literal["resume", "job"]
    candidate_id: str | None = None
    job_id: str | None = None
    title: str | None = None


class MatchAnalysisResponse(BaseModel):
    candidate_id: str
    job_id: str
    selected_model: ModelName
    predicted_match: MatchCategory
    match_probability: float = Field(..., ge=0.0, le=1.0)
    experimental_prediction_warning: str
    engineered_features: dict[str, float]
    resume_evidence: list[MatchEvidence]
    job_evidence: list[MatchEvidence]
    matched_skills: list[str]
    missing_required_skills: list[str]
    explanation: str
    explanation_generation_status: ExplanationStatus
    source_references: list[MatchSourceReference]
    retrieval_metadata: dict[str, Any]