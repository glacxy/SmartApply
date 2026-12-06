from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from starlette.concurrency import run_in_threadpool

from app.models.job import Job
from app.models.persistence import JobRecordResponse, SavedJobRequest, SavedJobResponse
from app.providers.job_provider import (
    JobProviderConfigurationError,
    JobProviderError,
    JobProvider,
    JobProviderTimeoutError,
    get_job_provider,
)
from app.services.document_ingestion_service import (
    DocumentIngestionError,
    DocumentIngestionService,
)
from app.services.job_service import search_jobs
from app.services.mongo_persistence_service import (
    MongoPersistenceService,
    PersistenceError,
    PersistenceRecordNotFound,
)
from app.services.runtime_resources import (
    get_document_ingestion_service,
    get_persistence_service,
)

router = APIRouter()


@router.get(
    "",
    response_model=list[Job],
    responses={
        502: {"description": "The job provider returned an error"},
        503: {"description": "Adzuna API credentials or configuration are missing"},
        504: {"description": "The Adzuna API request timed out"},
    },
)
async def list_jobs(
    query: Optional[str] = Query(default=None, description="Optional job search query"),
    location: Optional[str] = Query(
        default=None,
        description="Optional location to search for jobs",
    ),
    provider: JobProvider = Depends(get_job_provider),
    persistence: MongoPersistenceService = Depends(get_persistence_service),
    ingestion: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> list[Job]:
    try:
        jobs = await search_jobs(provider, query=query, location=location)
    except JobProviderConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except JobProviderTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except JobProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    for job in jobs:
        try:
            record = await persistence.upsert_job(job)
            indexed_chunks = await run_in_threadpool(
                ingestion.ingest_job,
                record.job,
            )
            await persistence.set_job_rag_status(
                job.job_id,
                "indexed",
                indexed_chunks,
            )
        except DocumentIngestionError:
            try:
                await persistence.set_job_rag_status(job.job_id, "failed")
            except PersistenceError:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Job results were saved, but their indexing status "
                        "could not be recorded."
                    ),
                ) from None
            raise HTTPException(
                status_code=503,
                detail=(
                    "Job results were saved, but RAG indexing is unavailable."
                ),
            ) from None
        except PersistenceError:
            raise HTTPException(
                status_code=503,
                detail="Job persistence is unavailable. Check MongoDB configuration.",
            ) from None
    return jobs


@router.get("/saved/{candidate_id}", response_model=list[SavedJobResponse])
async def list_saved_jobs(
    candidate_id: str,
    persistence: MongoPersistenceService = Depends(get_persistence_service),
) -> list[SavedJobResponse]:
    try:
        if await persistence.find_resume(candidate_id) is None:
            raise HTTPException(status_code=404, detail="Candidate was not found.")
        return await persistence.list_saved_jobs(candidate_id)
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="Saved jobs are unavailable from persistence.",
        ) from None


@router.get("/{job_id}", response_model=JobRecordResponse)
async def get_job(
    job_id: str,
    persistence: MongoPersistenceService = Depends(get_persistence_service),
) -> JobRecordResponse:
    try:
        record = await persistence.get_job(job_id)
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="Job persistence is unavailable.",
        ) from None
    if record is None:
        raise HTTPException(status_code=404, detail="Job was not found.")
    return record


@router.post("/{job_id}/save", response_model=SavedJobResponse, status_code=201)
async def save_job(
    job_id: str,
    request: SavedJobRequest,
    persistence: MongoPersistenceService = Depends(get_persistence_service),
) -> SavedJobResponse:
    try:
        return await persistence.save_job_for_candidate(
            request.candidate_id,
            job_id,
        )
    except PersistenceRecordNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="The job could not be saved. Check persistence availability.",
        ) from None


@router.delete(
    "/saved/{candidate_id}/{job_id}",
    status_code=204,
)
async def remove_saved_job(
    candidate_id: str,
    job_id: str,
    persistence: MongoPersistenceService = Depends(get_persistence_service),
) -> None:
    try:
        removed = await persistence.remove_saved_job(candidate_id, job_id)
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="The saved job could not be removed.",
        ) from None
    if not removed:
        raise HTTPException(status_code=404, detail="Saved job was not found.")
