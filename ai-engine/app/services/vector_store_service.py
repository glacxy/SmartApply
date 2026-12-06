import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings
from pydantic import ValidationError

from app.services.chunking_service import DocumentChunk
from app.services.embedding_service import EMBEDDING_DIMENSIONS


COLLECTION_NAME = "smartapply_documents"
DEFAULT_PERSIST_DIRECTORY = (
    Path(__file__).resolve().parents[2] / "data" / "rag" / "chroma_db"
)
DISTANCE_METRIC = "cosine"


class VectorStoreError(ValueError):
    pass


def create_persistent_client(
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
) -> Any:
    directory = Path(persist_directory)
    directory.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(directory),
        settings=Settings(anonymized_telemetry=False),
    )


def initialize_collection(
    client: Any,
    collection_name: str = COLLECTION_NAME,
) -> Any:
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": DISTANCE_METRIC},
        embedding_function=None,
    )
    metadata = collection.metadata or {}
    if metadata.get("hnsw:space") != DISTANCE_METRIC:
        raise VectorStoreError(
            "Collection '{}' uses distance metric {!r}; expected cosine.".format(
                collection_name,
                metadata.get("hnsw:space"),
            )
        )
    return collection


def _validate_chunk(
    value: DocumentChunk | Mapping[str, Any],
) -> DocumentChunk:
    if isinstance(value, DocumentChunk):
        return value
    if not isinstance(value, Mapping):
        raise VectorStoreError("Each chunk must be a DocumentChunk or mapping.")
    try:
        return DocumentChunk.model_validate(dict(value))
    except ValidationError as exc:
        fields = ", ".join(
            ".".join(str(part) for part in error["loc"]) or "<root>"
            for error in exc.errors(include_input=False, include_url=False)
        )
        raise VectorStoreError(
            "Chunk metadata is invalid; check fields: {}.".format(
                fields or "unknown"
            )
        ) from exc


def _json_scalar(value: Any, context: str) -> str | int | float | bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise VectorStoreError(
                "{} contains a non-finite numeric value.".format(context)
            )
        return value
    if isinstance(value, str):
        return value
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise VectorStoreError(
            "{} contains a value that cannot be represented as JSON.".format(
                context
            )
        ) from exc


def chunk_to_chroma_metadata(
    chunk: DocumentChunk | Mapping[str, Any],
) -> dict[str, str | int | float | bool]:
    prepared = _validate_chunk(chunk)
    metadata: dict[str, str | int | float | bool] = {
        "document_id": prepared.document_id,
        "source_type": prepared.source_type,
        "chunk_index": prepared.chunk_index,
        "title": prepared.title,
        "original_metadata_json": json.dumps(
            prepared.metadata,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
        "source_provenance_json": json.dumps(
            prepared.source,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
    }
    if prepared.candidate_id is not None:
        metadata["candidate_id"] = prepared.candidate_id
    if prepared.job_id is not None:
        metadata["job_id"] = prepared.job_id

    for key, value in prepared.metadata.items():
        metadata["metadata__{}".format(key)] = _json_scalar(
            value,
            "Document metadata",
        )
    for key, value in prepared.source.items():
        metadata["source__{}".format(key)] = _json_scalar(
            value,
            "Source provenance",
        )
    return metadata


def _validated_embedding_matrix(
    embeddings: Sequence[Sequence[float]] | np.ndarray,
    expected_count: int,
) -> np.ndarray:
    try:
        matrix = np.asarray(embeddings, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise VectorStoreError("Embeddings must be a numeric matrix.") from exc

    expected_shape = (expected_count, EMBEDDING_DIMENSIONS)
    if matrix.shape != expected_shape:
        raise VectorStoreError(
            "Embedding matrix shape {} does not match expected {}.".format(
                matrix.shape,
                expected_shape,
            )
        )
    if not np.isfinite(matrix).all():
        raise VectorStoreError("Embedding matrix contains non-finite values.")
    return matrix


class ChromaVectorStore:
    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
        collection_name: str = COLLECTION_NAME,
        client: Any | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.client = client or create_persistent_client(self.persist_directory)
        self.collection = initialize_collection(self.client, collection_name)

    @property
    def collection_name(self) -> str:
        return self.collection.name

    def count(self) -> int:
        return int(self.collection.count())

    def close(self) -> None:
        self.client.close()

    def exists(self, chunk_id: str) -> bool:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise VectorStoreError("chunk_id must be a non-empty string.")
        result = self.collection.get(ids=[chunk_id], include=["metadatas"])
        return bool(result["ids"])

    def get_by_id(self, chunk_id: str) -> dict[str, Any] | None:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise VectorStoreError("chunk_id must be a non-empty string.")
        result = self.collection.get(
            ids=[chunk_id],
            include=["documents", "embeddings", "metadatas"],
        )
        if not result["ids"]:
            return None
        vector = result["embeddings"][0]
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        return {
            "chunk_id": result["ids"][0],
            "document": result["documents"][0],
            "embedding": vector,
            "metadata": result["metadatas"][0],
        }

    def query_by_embedding(
        self,
        embedding: Sequence[float] | np.ndarray,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise VectorStoreError("top_k must be a positive integer.")
        query_vector = _validated_embedding_matrix([embedding], 1)
        collection_count = self.count()
        if collection_count == 0:
            return []

        query_options: dict[str, Any] = {
            "query_embeddings": query_vector.tolist(),
            "n_results": min(top_k, collection_count),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_options["where"] = where
        result = self.collection.query(**query_options)
        ids = result.get("ids") or [[]]
        if not ids or not ids[0]:
            return []

        documents = result.get("documents") or [[]]
        metadatas = result.get("metadatas") or [[]]
        distances = result.get("distances") or [[]]
        rows = (documents[0], metadatas[0], distances[0])
        if any(len(values) != len(ids[0]) for values in rows):
            raise VectorStoreError(
                "ChromaDB returned inconsistent query result fields."
            )

        matches = []
        for chunk_id, document, metadata, distance in zip(
            ids[0],
            documents[0],
            metadatas[0],
            distances[0],
        ):
            numeric_distance = float(distance)
            if not math.isfinite(numeric_distance):
                raise VectorStoreError(
                    "ChromaDB returned a non-finite query distance."
                )
            normalized_metadata = dict(metadata or {})
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": normalized_metadata.get("document_id"),
                    "chunk_text": document or "",
                    "metadata": normalized_metadata,
                    "distance": numeric_distance,
                    "similarity": 1.0 - numeric_distance,
                }
            )
        return matches

    def upsert_chunks(
        self,
        chunks: Iterable[DocumentChunk | Mapping[str, Any]],
        embeddings: Sequence[Sequence[float]] | np.ndarray,
    ) -> int:
        prepared_chunks = [_validate_chunk(chunk) for chunk in chunks]
        matrix = _validated_embedding_matrix(embeddings, len(prepared_chunks))
        if not prepared_chunks:
            return 0

        ids = [chunk.chunk_id for chunk in prepared_chunks]
        if len(set(ids)) != len(ids):
            raise VectorStoreError("Input chunks contain duplicate chunk_id values.")

        self.collection.upsert(
            ids=ids,
            documents=[chunk.chunk_text for chunk in prepared_chunks],
            embeddings=matrix.tolist(),
            metadatas=[
                chunk_to_chroma_metadata(chunk)
                for chunk in prepared_chunks
            ],
        )
        return len(prepared_chunks)

    def update_chunk(
        self,
        chunk: DocumentChunk | Mapping[str, Any],
        embedding: Sequence[float] | np.ndarray,
    ) -> None:
        prepared = _validate_chunk(chunk)
        if not self.exists(prepared.chunk_id):
            raise VectorStoreError(
                "Cannot update missing chunk_id '{}'.".format(prepared.chunk_id)
            )
        vector = _validated_embedding_matrix([embedding], 1)
        self.collection.update(
            ids=[prepared.chunk_id],
            documents=[prepared.chunk_text],
            embeddings=vector.tolist(),
            metadatas=[chunk_to_chroma_metadata(prepared)],
        )

    def delete_by_ids(self, chunk_ids: Sequence[str]) -> int:
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return 0
        if any(not isinstance(chunk_id, str) or not chunk_id.strip() for chunk_id in ids):
            raise VectorStoreError("All chunk IDs must be non-empty strings.")
        existing = self.collection.get(ids=ids, include=["metadatas"])["ids"]
        if existing:
            self.collection.delete(ids=existing)
        return len(existing)

    def get_chunk_ids(self, source_type: str, source_id: str) -> list[str]:
        if source_type not in {"resume", "job"}:
            raise VectorStoreError("source_type must be 'resume' or 'job'.")
        if not isinstance(source_id, str) or not source_id.strip():
            raise VectorStoreError("source_id must be a non-empty string.")
        identifier_field = "candidate_id" if source_type == "resume" else "job_id"
        result = self.collection.get(
            where={
                "$and": [
                    {"source_type": source_type},
                    {identifier_field: source_id},
                ]
            },
            include=["metadatas"],
        )
        return list(result.get("ids") or [])
