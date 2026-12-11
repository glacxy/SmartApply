import uuid
from pathlib import Path

import pymupdf
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.models.persistence import ResumeRecordResponse, ResumeUploadRecordResponse
from app.models.resume import ResumeData
from app.services.document_ingestion_service import (
    DocumentIngestionError,
    DocumentIngestionService,
)
from app.services.mongo_persistence_service import (
    MongoPersistenceService,
    PersistenceError,
)
from app.services.resume_service import (
    extract_text_from_pdf,
    parse_resume,
)
from app.services.runtime_resources import (
    get_document_ingestion_service,
    get_persistence_service,
)

router = APIRouter()


@router.post("/upload", response_model=ResumeUploadRecordResponse)
async def upload_resume(
    file: UploadFile = File(...),
    persistence: MongoPersistenceService = Depends(get_persistence_service),
    ingestion: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> ResumeUploadRecordResponse:
    filename = Path(file.filename or "resume.pdf").name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed.",
        )

    max_size = 5 * 1024 * 1024
    file_bytes = await file.read(max_size + 1)
    if len(file_bytes) > max_size:
        raise HTTPException(
            status_code=400,
            detail="File size must be 5 MB or smaller.",
        )
    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )
    if not file_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file.",
        )

    try:
        text = extract_text_from_pdf(file_bytes)
    except (pymupdf.FileDataError, ValueError):
        raise HTTPException(status_code=400, detail="The uploaded PDF is invalid.") from None
    if not text.strip():
        raise HTTPException(
            status_code=422,
            detail="No readable text was found in the PDF. Upload a text-based resume.",
        )
    resume_data = ResumeData.model_validate(parse_resume(text))
    candidate_id = "candidate-" + uuid.uuid4().hex
    try:
        record = await persistence.save_resume(
            candidate_id,
            filename,
            resume_data,
            extracted_text=text,
        )
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="Resume persistence is unavailable. Check MongoDB configuration.",
        ) from None

    try:
        indexed_chunks = await run_in_threadpool(
            ingestion.ingest_resume,
            candidate_id,
            record.resume,
        )
    except DocumentIngestionError:
        try:
            await persistence.set_resume_rag_status(candidate_id, "failed")
        except PersistenceError:
            raise HTTPException(
                status_code=503,
                detail="The resume was saved, but its indexing status could not be recorded.",
            ) from None
        return ResumeUploadRecordResponse(
            **record.model_dump(exclude={"rag_status"}),
            rag_status="failed",
            indexing_message=(
                "The resume was saved, but RAG evidence could not be indexed."
            ),
        )

    try:
        await persistence.set_resume_rag_status(candidate_id, "indexed")
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="The resume was indexed, but its status could not be recorded.",
        ) from None
    return ResumeUploadRecordResponse(
        **record.model_dump(exclude={"rag_status"}),
        rag_status="indexed",
        indexed_chunks=indexed_chunks,
    )


@router.get("/{candidate_id}", response_model=ResumeRecordResponse)
async def get_resume(
    candidate_id: str,
    persistence: MongoPersistenceService = Depends(get_persistence_service),
) -> ResumeRecordResponse:
    if not candidate_id.strip() or len(candidate_id) > 200:
        raise HTTPException(status_code=422, detail="Invalid candidate_id.")
    try:
        record = await persistence.find_resume(candidate_id)
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="Resume persistence is unavailable.",
        ) from None
    if record is None:
        raise HTTPException(status_code=404, detail="Candidate was not found.")
    return record
