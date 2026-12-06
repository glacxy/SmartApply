import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from app.services.chunking_service import DocumentChunk
from app.services.embedding_service import EMBEDDING_DIMENSIONS
from app.services.vector_store_service import (
    COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    ChromaVectorStore,
    VectorStoreError,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data" / "rag" / "chunks.json"
DEFAULT_EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "rag" / "chunk_embeddings.npy"
DEFAULT_EMBEDDING_METADATA_PATH = (
    PROJECT_ROOT / "data" / "rag" / "chunk_embedding_metadata.json"
)


class IngestionError(ValueError):
    pass


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise IngestionError(
            "Could not read {} from '{}': {}".format(description, path, exc)
        ) from exc
    except json.JSONDecodeError as exc:
        raise IngestionError(
            "{} is not valid JSON: '{}'.".format(description, path)
        ) from exc
    if not isinstance(value, dict):
        raise IngestionError("{} must be a JSON object.".format(description))
    return value


def _validate_chunks(value: Any) -> list[DocumentChunk]:
    if not isinstance(value, list):
        raise IngestionError("Chunk file must contain a JSON array.")

    chunks = []
    seen_ids = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise IngestionError(
                "Chunk at index {} must be a JSON object.".format(index)
            )
        try:
            chunk = DocumentChunk.model_validate(item)
        except ValidationError as exc:
            fields = ", ".join(
                ".".join(str(part) for part in error["loc"]) or "<root>"
                for error in exc.errors(include_input=False, include_url=False)
            )
            raise IngestionError(
                "Chunk at index {} is invalid; check fields: {}.".format(
                    index,
                    fields or "unknown",
                )
            ) from exc
        if chunk.chunk_id in seen_ids:
            raise IngestionError(
                "Chunk file contains duplicate chunk_id '{}'.".format(chunk.chunk_id)
            )
        seen_ids.add(chunk.chunk_id)
        chunks.append(chunk)
    return chunks


def align_embeddings_to_chunks(
    chunks_payload: Any,
    embeddings: np.ndarray,
    embedding_metadata: dict[str, Any],
) -> tuple[list[DocumentChunk], np.ndarray]:
    chunks = _validate_chunks(chunks_payload)
    if embedding_metadata.get("embedding_dimensions") != EMBEDDING_DIMENSIONS:
        raise IngestionError(
            "Embedding manifest dimension must be {}; found {!r}.".format(
                EMBEDDING_DIMENSIONS,
                embedding_metadata.get("embedding_dimensions"),
            )
        )

    chunk_ids = [chunk.chunk_id for chunk in chunks]
    row_chunk_ids = embedding_metadata.get("embedding_row_chunk_ids")
    if not isinstance(row_chunk_ids, list) or any(
        not isinstance(chunk_id, str) or not chunk_id for chunk_id in row_chunk_ids
    ):
        raise IngestionError(
            "Embedding manifest must contain embedding_row_chunk_ids as a string array."
        )
    if len(set(row_chunk_ids)) != len(row_chunk_ids):
        raise IngestionError("Embedding manifest contains duplicate chunk IDs.")
    if len(row_chunk_ids) != len(chunks):
        raise IngestionError(
            "Embedding row mapping contains {} IDs for {} chunks.".format(
                len(row_chunk_ids),
                len(chunks),
            )
        )
    if set(row_chunk_ids) != set(chunk_ids):
        raise IngestionError(
            "Embedding row chunk IDs do not exactly match the chunk file IDs."
        )

    matrix = np.asarray(embeddings, dtype=np.float32)
    expected_shape = (len(row_chunk_ids), EMBEDDING_DIMENSIONS)
    if matrix.shape != expected_shape:
        raise IngestionError(
            "Embedding matrix shape {} does not match expected {}.".format(
                matrix.shape,
                expected_shape,
            )
        )
    if not np.isfinite(matrix).all():
        raise IngestionError("Embedding matrix contains non-finite values.")

    manifest_count = embedding_metadata.get("chunk_count")
    if manifest_count is not None and manifest_count != len(chunks):
        raise IngestionError(
            "Embedding manifest chunk_count {} does not match {} chunks.".format(
                manifest_count,
                len(chunks),
            )
        )

    row_by_chunk_id = {
        chunk_id: row_index
        for row_index, chunk_id in enumerate(row_chunk_ids)
    }
    if not chunks:
        return chunks, np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32)
    aligned = np.stack(
        [matrix[row_by_chunk_id[chunk.chunk_id]] for chunk in chunks]
    ).astype(np.float32, copy=False)
    return chunks, aligned


def load_chunk_artifacts(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    embedding_metadata_path: Path = DEFAULT_EMBEDDING_METADATA_PATH,
) -> tuple[list[DocumentChunk], np.ndarray]:
    try:
        chunks_payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise IngestionError(
            "Could not read chunks from '{}': {}".format(chunks_path, exc)
        ) from exc
    except json.JSONDecodeError as exc:
        raise IngestionError(
            "Chunk file is not valid JSON: '{}'.".format(chunks_path)
        ) from exc

    try:
        embeddings = np.load(embeddings_path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise IngestionError(
            "Could not read NumPy embeddings from '{}': {}".format(
                embeddings_path,
                exc,
            )
        ) from exc

    metadata = _read_json_object(
        embedding_metadata_path,
        "embedding metadata",
    )
    return align_embeddings_to_chunks(
        chunks_payload,
        embeddings,
        metadata,
    )


def ingest_chunk_artifacts(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    embedding_metadata_path: Path = DEFAULT_EMBEDDING_METADATA_PATH,
    persist_directory: Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = COLLECTION_NAME,
    vector_store: ChromaVectorStore | None = None,
) -> dict[str, Any]:
    chunks, embeddings = load_chunk_artifacts(
        chunks_path,
        embeddings_path,
        embedding_metadata_path,
    )
    owns_store = vector_store is None
    store = vector_store if vector_store is not None else ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    try:
        before_count = store.count()
        upserted_count = store.upsert_chunks(chunks, embeddings)
        after_count = store.count()
    finally:
        if owns_store:
            store.close()
    return {
        "collection_name": store.collection_name,
        "chunk_count": len(chunks),
        "upserted_count": upserted_count,
        "count_before": before_count,
        "count_after": after_count,
        "persist_directory": str(store.persist_directory),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate Step 8 chunk/embedding alignment and upsert vectors into "
            "the persistent ChromaDB collection."
        )
    )
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS_PATH)
    parser.add_argument(
        "--embedding-metadata",
        type=Path,
        default=DEFAULT_EMBEDDING_METADATA_PATH,
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_PERSIST_DIRECTORY)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    args = parser.parse_args()

    try:
        result = ingest_chunk_artifacts(
            chunks_path=args.chunks,
            embeddings_path=args.embeddings,
            embedding_metadata_path=args.embedding_metadata,
            persist_directory=args.db_path,
            collection_name=args.collection,
        )
    except (IngestionError, VectorStoreError) as exc:
        parser.error(str(exc))

    if result["chunk_count"] == 0:
        print(
            "No chunks to ingest. Collection '{}' is initialized and unchanged "
            "(count: {}).".format(
                result["collection_name"],
                result["count_after"],
            )
        )
    else:
        print(
            "Upserted {} chunk(s) into '{}' (count: {} -> {}).".format(
                result["upserted_count"],
                result["collection_name"],
                result["count_before"],
                result["count_after"],
            )
        )
    print("Persistent database: {}".format(result["persist_directory"]))


if __name__ == "__main__":
    main()
