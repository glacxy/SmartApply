import argparse
import json
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from app.services.chunk_embedding_service import (
    ChunkEmbeddingError,
    generate_chunk_embeddings,
)
from app.services.chunking_service import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingError,
    DocumentChunk,
    TokenCounter,
    chunk_documents,
    validate_chunk_settings,
)
from app.services.embedding_service import (
    DEFAULT_MODEL_NAME,
    EMBEDDING_DIMENSIONS,
    EmbeddingError,
    get_embedding_model,
    get_embedding_model_name,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "rag" / "prepared_documents.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "rag"


class ChunkEmbeddingPipelineError(RuntimeError):
    pass


def _read_prepared_documents(input_path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ChunkEmbeddingPipelineError(
            "Could not read prepared documents from '{}': {}".format(
                input_path, exc
            )
        ) from exc
    except json.JSONDecodeError as exc:
        raise ChunkEmbeddingPipelineError(
            "Prepared document file is not valid JSON: {}".format(input_path)
        ) from exc

    if not isinstance(payload, list):
        raise ChunkEmbeddingPipelineError(
            "Prepared document input must be a JSON array."
        )
    if any(not isinstance(document, dict) for document in payload):
        raise ChunkEmbeddingPipelineError(
            "Every prepared document must be a JSON object."
        )
    return payload


def _model_token_counter(model: Any) -> tuple[TokenCounter, int, int]:
    try:
        first_module = model._first_module()
        tokenizer = first_module.tokenizer
        max_sequence_length = int(model.max_seq_length)
        special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ChunkEmbeddingPipelineError(
            "The embedding model does not expose a compatible tokenizer and "
            "maximum sequence length."
        ) from exc

    usable_tokens = max_sequence_length - special_tokens
    if usable_tokens < 1:
        raise ChunkEmbeddingPipelineError(
            "The embedding model sequence limit leaves no room for text tokens."
        )

    def count_tokens(text: str) -> int:
        return len(
            tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
            )
        )

    return count_tokens, usable_tokens, max_sequence_length


def _sentence_transformers_version() -> str | None:
    try:
        return version("sentence-transformers")
    except PackageNotFoundError:
        return None


def _save_outputs(
    chunks: list[DocumentChunk],
    embeddings: np.ndarray,
    output_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, str]:
    chunks_path = output_dir / "chunks.json"
    embeddings_path = output_dir / "chunk_embeddings.npy"
    metadata_path = output_dir / "chunk_embedding_metadata.json"
    chunk_payload = [
        chunk.model_dump(mode="json", exclude_none=True)
        for chunk in chunks
    ]

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        chunks_path.write_text(
            json.dumps(chunk_payload, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        with embeddings_path.open("wb") as artifact:
            np.save(artifact, embeddings, allow_pickle=False)
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as exc:
        raise ChunkEmbeddingPipelineError(
            "Could not save chunking outputs under '{}': {}".format(output_dir, exc)
        ) from exc

    return {
        "chunks": str(chunks_path),
        "embeddings": str(embeddings_path),
        "metadata": str(metadata_path),
    }


def run_chunk_embedding_pipeline(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, Any]:
    validate_chunk_settings(chunk_size, chunk_overlap)
    prepared_documents = _read_prepared_documents(input_path)

    model_name = DEFAULT_MODEL_NAME
    model_version = None
    tokenization_method = "Sentence Transformers tokenizer"
    model_max_sequence_length = None
    effective_chunk_size: int | None = None

    if prepared_documents:
        try:
            model_name = get_embedding_model_name()
            model = get_embedding_model()
        except EmbeddingError as exc:
            raise ChunkEmbeddingPipelineError(
                "Could not load the configured Sentence Transformer model."
            ) from exc

        token_counter, model_token_limit, model_max_sequence_length = (
            _model_token_counter(model)
        )
        effective_chunk_size = min(chunk_size, model_token_limit)
        if chunk_overlap >= effective_chunk_size:
            raise ChunkEmbeddingPipelineError(
                "chunk_overlap must be smaller than the model's effective chunk "
                "size ({} tokens).".format(effective_chunk_size)
            )

        chunks = chunk_documents(
            prepared_documents,
            chunk_size=effective_chunk_size,
            chunk_overlap=chunk_overlap,
            token_counter=token_counter,
        )
        try:
            embeddings = generate_chunk_embeddings(chunks)
        except ChunkEmbeddingError as exc:
            raise ChunkEmbeddingPipelineError(str(exc)) from exc
        model_version = _sentence_transformers_version()
    else:
        chunks = []
        embeddings = np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32)
        tokenization_method = "not loaded; no prepared documents"

    if embeddings.shape != (len(chunks), EMBEDDING_DIMENSIONS):
        raise ChunkEmbeddingPipelineError(
            "Embedding matrix shape {} does not match {} chunks and {} dimensions."
            .format(embeddings.shape, len(chunks), EMBEDDING_DIMENSIONS)
        )

    metadata = {
        "input_path": str(input_path),
        "model_name": model_name,
        "sentence_transformers_version": model_version,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "embedding_dtype": str(embeddings.dtype),
        "embedding_normalized": True,
        "prepared_document_count": len(prepared_documents),
        "chunk_count": len(chunks),
        "chunk_size_requested": chunk_size,
        "chunk_size_effective": effective_chunk_size,
        "chunk_overlap": chunk_overlap,
        "tokenization_method": tokenization_method,
        "model_max_sequence_length": model_max_sequence_length,
        "embedding_row_chunk_ids": [chunk.chunk_id for chunk in chunks],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    files = _save_outputs(chunks, embeddings, output_dir, metadata)
    return {
        "metadata": metadata,
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split prepared documents into metadata-preserving chunks and "
            "generate one Sentence Transformer embedding per chunk."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()

    try:
        result = run_chunk_embedding_pipeline(
            input_path=args.input,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except (ChunkEmbeddingPipelineError, ChunkingError) as exc:
        parser.error(str(exc))

    metadata = result["metadata"]
    if metadata["chunk_count"] == 0:
        print(
            "No prepared documents found; wrote empty chunks and a "
            "(0, {}) embedding matrix without loading the model.".format(
                EMBEDDING_DIMENSIONS
            )
        )
    else:
        print("Prepared documents: {}".format(metadata["prepared_document_count"]))
        print("Chunks and embeddings: {}".format(metadata["chunk_count"]))
        print("Embedding model: {}".format(metadata["model_name"]))
        print("Embedding dimensions: {}".format(metadata["embedding_dimensions"]))
        print("Effective chunk size: {}".format(metadata["chunk_size_effective"]))
    print("Output files: {}".format(result["files"]))


if __name__ == "__main__":
    main()
