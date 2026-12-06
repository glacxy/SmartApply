from collections.abc import Callable, Sequence
from typing import Any

from app.models.job import Job
from app.models.resume import ResumeData
from app.services.chunk_embedding_service import (
    ChunkEmbeddingError,
    generate_chunk_embeddings,
)
from app.services.chunking_service import (
    ChunkingError,
    DocumentChunk,
    chunk_document,
)
from app.services.document_preparation_service import (
    DocumentPreparationError,
    PreparedDocument,
    prepare_job_document,
    prepare_resume_document,
)
from app.services.vector_store_service import ChromaVectorStore, VectorStoreError


class DocumentIngestionError(RuntimeError):
    pass


class DocumentIngestionService:
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_generator: Callable[
            [Sequence[DocumentChunk]], Any
        ] = generate_chunk_embeddings,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator

    def ingest_resume(self, candidate_id: str, resume: ResumeData) -> int:
        try:
            document = prepare_resume_document(candidate_id, resume)
        except DocumentPreparationError as exc:
            raise DocumentIngestionError(
                "The resume could not be prepared for RAG indexing."
            ) from exc
        return self._ingest(document, "resume", candidate_id)

    def ingest_job(self, job: Job) -> int:
        try:
            document = prepare_job_document(job)
        except DocumentPreparationError as exc:
            raise DocumentIngestionError(
                "The job could not be prepared for RAG indexing."
            ) from exc
        return self._ingest(document, "job", job.job_id)

    def _ingest(
        self,
        document: PreparedDocument,
        source_type: str,
        source_id: str,
    ) -> int:
        try:
            chunks = chunk_document(document)
            if not chunks:
                raise DocumentIngestionError(
                    "The document produced no usable evidence chunks."
                )
            embeddings = self.embedding_generator(chunks)
            previous_ids = set(
                self.vector_store.get_chunk_ids(source_type, source_id)
            )
            current_ids = {chunk.chunk_id for chunk in chunks}
            indexed = self.vector_store.upsert_chunks(chunks, embeddings)
            stale_ids = previous_ids - current_ids
            if stale_ids:
                self.vector_store.delete_by_ids(sorted(stale_ids))
            return indexed
        except (
            ChunkingError,
            ChunkEmbeddingError,
            DocumentPreparationError,
            VectorStoreError,
        ) as exc:
            raise DocumentIngestionError(
                "The document could not be prepared or indexed for RAG."
            ) from exc