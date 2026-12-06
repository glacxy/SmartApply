from functools import lru_cache

from app.services.document_ingestion_service import DocumentIngestionService
from app.services.mongo_persistence_service import MongoPersistenceService
from app.services.vector_store_service import ChromaVectorStore


@lru_cache(maxsize=1)
def get_persistence_service() -> MongoPersistenceService:
    return MongoPersistenceService()


@lru_cache(maxsize=1)
def get_vector_store() -> ChromaVectorStore:
    return ChromaVectorStore()


@lru_cache(maxsize=1)
def get_document_ingestion_service() -> DocumentIngestionService:
    return DocumentIngestionService(get_vector_store())


async def close_runtime_resources() -> None:
    if get_persistence_service.cache_info().currsize:
        await get_persistence_service().close()
    get_document_ingestion_service.cache_clear()
    if get_vector_store.cache_info().currsize:
        get_vector_store().close()
    get_vector_store.cache_clear()
    get_persistence_service.cache_clear()