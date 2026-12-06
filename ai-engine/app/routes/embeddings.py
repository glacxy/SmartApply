from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.models.job import Job
from app.models.resume import ResumeData
from app.services.embedding_service import EmbeddingError, generate_embedding
from app.services.text_preparation_service import (
    prepare_job_text,
    prepare_resume_text,
)

router = APIRouter()


class EmbeddingRequest(BaseModel):
    resume: ResumeData
    job: Job


class EmbeddingResponse(BaseModel):
    resume_text: str
    job_text: str
    resume_embedding: list[float]
    job_embedding: list[float]
    dimensions: int
    resume: ResumeData
    job: Job


@router.post("", response_model=EmbeddingResponse)
def generate_embeddings(request: EmbeddingRequest) -> EmbeddingResponse:
    resume_text = prepare_resume_text(request.resume)
    job_text = prepare_job_text(request.job)
    if not resume_text:
        raise HTTPException(status_code=400, detail="Resume contains no usable text.")
    if not job_text:
        raise HTTPException(status_code=400, detail="Job contains no usable text.")

    try:
        resume_embedding = generate_embedding(resume_text)
        job_embedding = generate_embedding(job_text)
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if len(resume_embedding) != len(job_embedding):
        raise HTTPException(
            status_code=502,
            detail="Resume and job embeddings have inconsistent dimensions.",
        )

    return EmbeddingResponse(
        resume_text=resume_text,
        job_text=job_text,
        resume_embedding=resume_embedding,
        job_embedding=job_embedding,
        dimensions=len(resume_embedding),
        resume=request.resume,
        job=request.job,
    )
