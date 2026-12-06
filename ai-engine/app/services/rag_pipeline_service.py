from typing import Literal

from pydantic import ValidationError

from app.models.rag import RAGResponse, SourceReference
from app.services.llm_service import LLMService
from app.services.rag_prompts import SYSTEM_PROMPT, build_user_prompt
from app.services.rag_retrieval_service import SemanticRetriever


NO_CONTEXT_ANSWER = (
    "I could not find relevant resume or job information in the indexed "
    "documents, so I cannot answer from the available evidence."
)


class RAGPipeline:
    def __init__(
        self,
        retriever: SemanticRetriever,
        llm_service: LLMService,
    ) -> None:
        self.retriever = retriever
        self.llm_service = llm_service

    async def ask(
        self,
        question: str,
        top_k: int = 5,
        source_type: Literal["resume", "job"] | None = None,
        candidate_id: str | None = None,
        job_id: str | None = None,
    ) -> RAGResponse:
        retrieval = self.retriever.retrieve(
            question=question,
            top_k=top_k,
            source_type=source_type,
            candidate_id=candidate_id,
            job_id=job_id,
        )
        source_references = [
            SourceReference(
                chunk_id=chunk["chunk_id"],
                document_id=chunk.get("document_id"),
                source_type=chunk.get("metadata", {}).get("source_type"),
                candidate_id=chunk.get("metadata", {}).get("candidate_id"),
                job_id=chunk.get("metadata", {}).get("job_id"),
                title=chunk.get("metadata", {}).get("title"),
            )
            for chunk in retrieval.chunks
        ]

        if not retrieval.chunks:
            return RAGResponse(
                question=question.strip(),
                answer=NO_CONTEXT_ANSWER,
                retrieved_chunks=[],
                source_references=[],
                provider=None,
                model=None,
                generation_status="skipped_no_context",
                retrieval_metadata=retrieval.metadata,
            )

        generation = await self.llm_service.generate_answer(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=build_user_prompt(question.strip(), retrieval.chunks),
        )
        try:
            return RAGResponse(
                question=question.strip(),
                answer=generation["answer"],
                retrieved_chunks=retrieval.chunks,
                source_references=source_references,
                provider=generation["provider"],
                model=generation["model"],
                generation_status="generated",
                retrieval_metadata=retrieval.metadata,
            )
        except ValidationError as exc:
            raise RuntimeError(
                "The RAG pipeline produced an invalid response."
            ) from exc
