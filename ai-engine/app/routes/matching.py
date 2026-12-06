from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException

from app.models.job import Job
from app.models.matching import MatchAnalysisRequest, MatchAnalysisResponse
from app.models.persistence import MatchAnalysisHistoryItem
from app.models.resume import ResumeData
from app.services.embedding_service import EmbeddingError
from app.services.llm_provider import LLMError
from app.services.llm_service import LLMService
from app.services.matching_records_service import (
    MatchingRecordInvalid,
    MatchingRecordLookupUnavailable,
    MatchingRecordNotFound,
    MatchingRecordService,
)
from app.services.ml_matching_service import (
    MLMatchingError,
    MLMatchingService,
    ModelArtifactError,
)
from app.services.ml_rag_orchestration_service import MLRAGOrchestrationService
from app.services.mongo_persistence_service import (
    MongoPersistenceService,
    PersistenceError,
)
from app.services.query_embedding_service import QueryEmbeddingError
from app.services.rag_retrieval_service import (
    RetrievalValidationError,
    SemanticRetriever,
)
from app.services.vector_store_service import VectorStoreError
from app.services.runtime_resources import get_persistence_service, get_vector_store


router = APIRouter()


def get_matching_record_service(
    persistence: MongoPersistenceService = Depends(get_persistence_service),
) -> MatchingRecordService:
    return MatchingRecordService(
        candidate_lookup=persistence.find_resume_data,
        job_lookup=persistence.find_job_data,
    )


@lru_cache(maxsize=1)
def get_ml_rag_orchestrator() -> MLRAGOrchestrationService:
    vector_store = get_vector_store()
    return MLRAGOrchestrationService(
        ml_matching_service=MLMatchingService(),
        retriever=SemanticRetriever(vector_store),
        llm_service=LLMService(),
    )


@router.post(
    "/analyze",
    response_model=MatchAnalysisResponse,
    responses={
        404: {"description": "Candidate or job record was not found"},
        422: {"description": "The request or matching inputs are invalid"},
        503: {
            "description": (
                "Record lookup, model, embedding, or RAG service unavailable"
            )
        },
    },
)
async def analyze_match(
    request: MatchAnalysisRequest,
    record_service: MatchingRecordService = Depends(get_matching_record_service),
    orchestrator: MLRAGOrchestrationService = Depends(get_ml_rag_orchestrator),
    persistence: MongoPersistenceService = Depends(get_persistence_service),
) -> MatchAnalysisResponse:
    try:
        resume: ResumeData = await record_service.get_candidate(request.candidate_id)
        job: Job = await record_service.get_job(request.job_id)
    except MatchingRecordNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MatchingRecordLookupUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except MatchingRecordInvalid as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="Candidate and job records are unavailable from persistence.",
        ) from None

    try:
        analysis = await orchestrator.analyze(
            candidate_id=request.candidate_id,
            job_id=request.job_id,
            resume=resume,
            job=job,
            model_name=request.model_name,
        )
        await persistence.save_analysis(analysis)
        return analysis
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="The match analysis could not be saved to persistence.",
        ) from None
    except ModelArtifactError:
        raise HTTPException(
            status_code=503,
            detail="The selected trained matching model is unavailable.",
        ) from None
    except MLMatchingError:
        raise HTTPException(
            status_code=503,
            detail="The matching model or feature-generation service is unavailable.",
        ) from None
    except RetrievalValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except VectorStoreError:
        raise HTTPException(
            status_code=503,
            detail="The RAG evidence store is temporarily unavailable.",
        ) from None
    except (EmbeddingError, QueryEmbeddingError):
        raise HTTPException(
            status_code=503,
            detail="The embedding service is temporarily unavailable.",
        ) from None
    except LLMError:
        raise HTTPException(
            status_code=503,
            detail="The explanation service is temporarily unavailable.",
        ) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get(
    "/history/{candidate_id}",
    response_model=list[MatchAnalysisHistoryItem],
)
async def list_match_history(
    candidate_id: str,
    persistence: MongoPersistenceService = Depends(get_persistence_service),
) -> list[MatchAnalysisHistoryItem]:
    try:
        if await persistence.find_resume(candidate_id) is None:
            raise HTTPException(status_code=404, detail="Candidate was not found.")
        return await persistence.list_analysis_history(candidate_id)
    except PersistenceError:
        raise HTTPException(
            status_code=503,
            detail="Match history is unavailable from persistence.",
        ) from None