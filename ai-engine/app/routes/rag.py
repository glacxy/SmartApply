from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException

from app.models.rag import RAGAskRequest, RAGResponse
from app.services.llm_provider import LLMConfigurationError, LLMProviderError
from app.services.query_embedding_service import QueryEmbeddingError
from app.services.rag_pipeline_service import RAGPipeline
from app.services.rag_retrieval_service import (
    RetrievalValidationError,
    SemanticRetriever,
)
from app.services.llm_service import LLMService
from app.services.vector_store_service import ChromaVectorStore, VectorStoreError


router = APIRouter()


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    vector_store = ChromaVectorStore()
    return RAGPipeline(
        retriever=SemanticRetriever(vector_store),
        llm_service=LLMService(),
    )


@router.post(
    "/ask",
    response_model=RAGResponse,
    responses={
        502: {"description": "The configured LLM provider returned an error"},
        503: {"description": "The RAG model, vector store, or LLM is unavailable"},
    },
)
async def ask_rag(
    request: RAGAskRequest,
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> RAGResponse:
    try:
        return await pipeline.ask(
            question=request.question,
            top_k=request.top_k,
            source_type=request.source_type,
            candidate_id=request.candidate_id,
            job_id=request.job_id,
        )
    except RetrievalValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (LLMConfigurationError, QueryEmbeddingError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except VectorStoreError:
        raise HTTPException(
            status_code=503,
            detail="The RAG vector store is temporarily unavailable.",
        ) from None
