import argparse
import json
import re
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Optional

import numpy as np

from scripts.dataset.common import read_dataset
from scripts.feature_engineering.utils import (
    DEFAULT_EMBEDDINGS_DIR,
    DEFAULT_INPUT_PATH,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_PREPROCESSING,
    MODEL_NAME,
    MODEL_REVISION,
    FeatureEngineeringError,
    build_record_ids,
    normalize_embedding_text,
    text_fingerprint,
    text_hash,
)


def sentence_transformers_version() -> str:
    try:
        return version("sentence-transformers")
    except PackageNotFoundError as exc:
        raise FeatureEngineeringError(
            "sentence-transformers is not installed. Run "
            "'python -m pip install -r requirements.txt'."
        ) from exc


def load_sentence_transformer() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise FeatureEngineeringError(
            "sentence-transformers is not installed. Run "
            "'python -m pip install -r requirements.txt'."
        ) from exc

    return SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)


def read_manifest(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as source:
            manifest = json.load(source)
    except json.JSONDecodeError as exc:
        raise FeatureEngineeringError(
            "Embedding metadata JSON is invalid: {}.".format(path)
        ) from exc
    if not isinstance(manifest, dict):
        raise FeatureEngineeringError(
            "Embedding metadata must contain a JSON object: {}.".format(path)
        )
    return manifest


def load_cached_artifact(
    embeddings_dir: Path,
    manifest: Optional[dict[str, Any]],
    artifact_name: str,
    record_ids: list[str],
    texts: list[str],
    package_version: str,
) -> Optional[np.ndarray]:
    if not manifest:
        return None
    if (
        manifest.get("model_name") != MODEL_NAME
        or manifest.get("requested_revision") != MODEL_REVISION
        or manifest.get("sentence_transformers_version") != package_version
        or manifest.get("embedding_dimensions") != EMBEDDING_DIMENSIONS
    ):
        return None

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        return None
    metadata = artifacts.get(artifact_name)
    if not isinstance(metadata, dict):
        return None
    if (
        metadata.get("record_ids") != record_ids
        or metadata.get("text_fingerprint")
        != text_fingerprint(record_ids, texts)
    ):
        return None

    path = embeddings_dir / metadata.get("filename", "")
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as artifact:
        if not {"record_ids", "embeddings", "text_hashes"}.issubset(artifact.files):
            raise FeatureEngineeringError(
                "Cached artifact {} is missing required arrays.".format(path)
            )
        cached_ids = artifact["record_ids"].astype(str).tolist()
        cached_hashes = artifact["text_hashes"].astype(str).tolist()
        embeddings = np.asarray(artifact["embeddings"], dtype=np.float32)
    expected_hashes = [text_hash(text) for text in texts]
    if cached_ids != record_ids or cached_hashes != expected_hashes:
        return None
    if embeddings.shape != (len(record_ids), EMBEDDING_DIMENSIONS):
        return None
    if not np.isfinite(embeddings).all():
        raise FeatureEngineeringError(
            "Cached artifact {} contains non-finite vectors.".format(path)
        )
    return embeddings


def resolved_model_revision(model: Any) -> str:
    first_module = model._first_module()
    auto_model = getattr(first_module, "auto_model", None)
    config = getattr(auto_model, "config", None)
    return getattr(config, "_commit_hash", None) or MODEL_REVISION


def generate_embeddings(
    input_path: Path = DEFAULT_INPUT_PATH,
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    batch_size: int = 32,
) -> dict[str, Any]:
    if batch_size < 1:
        raise FeatureEngineeringError("batch_size must be a positive integer.")
    rows = read_dataset(input_path)
    record_ids = build_record_ids(rows)
    resume_texts = [
        normalize_embedding_text(row.get("resume_text", "")) for row in rows
    ]
    job_texts = [
        normalize_embedding_text(row.get("job_description", "")) for row in rows
    ]
    package_version = sentence_transformers_version()
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = embeddings_dir / "embedding_metadata.json"
    manifest = read_manifest(manifest_path)

    cached_resume = load_cached_artifact(
        embeddings_dir,
        manifest,
        "resume",
        record_ids,
        resume_texts,
        package_version,
    )
    cached_jobs = load_cached_artifact(
        embeddings_dir,
        manifest,
        "job_description",
        record_ids,
        job_texts,
        package_version,
    )

    cached_vectors: dict[str, np.ndarray] = {}
    if cached_resume is not None:
        for text, vector in zip(resume_texts, cached_resume):
            if text:
                cached_vectors.setdefault(text, vector)
    if cached_jobs is not None:
        for text, vector in zip(job_texts, cached_jobs):
            if text:
                cached_vectors.setdefault(text, vector)

    required_texts = []
    seen_texts = set(cached_vectors)
    for texts, cache in ((resume_texts, cached_resume), (job_texts, cached_jobs)):
        if cache is None:
            for text in texts:
                if text and text not in seen_texts:
                    required_texts.append(text)
                    seen_texts.add(text)

    cached_revision = (
        manifest.get("resolved_revision")
        if isinstance(manifest, dict)
        and manifest.get("model_name") == MODEL_NAME
        else None
    )
    model_revision = (
        cached_revision
        if isinstance(cached_revision, str)
        and re.fullmatch(r"[0-9a-f]{40}", cached_revision)
        else MODEL_REVISION
    )
    if required_texts:
        model = load_sentence_transformer()
        model_dimensions = model.get_sentence_embedding_dimension()
        if model_dimensions != EMBEDDING_DIMENSIONS:
            raise FeatureEngineeringError(
                "Model returned {} dimensions; expected {}.".format(
                    model_dimensions, EMBEDDING_DIMENSIONS
                )
            )
        encoded = model.encode(
            required_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        encoded = np.asarray(encoded, dtype=np.float32)
        if encoded.shape != (len(required_texts), EMBEDDING_DIMENSIONS):
            raise FeatureEngineeringError(
                "Model returned embedding shape {}; expected ({}, {}).".format(
                    encoded.shape, len(required_texts), EMBEDDING_DIMENSIONS
                )
            )
        if not np.isfinite(encoded).all():
            raise FeatureEngineeringError("Model returned non-finite embedding values.")
        cached_vectors.update(zip(required_texts, encoded))
        model_revision = resolved_model_revision(model)

    def materialize(texts: list[str], cached: Optional[np.ndarray]) -> np.ndarray:
        if cached is not None:
            return cached
        vectors = [
            cached_vectors[text]
            if text
            else np.zeros(EMBEDDING_DIMENSIONS, dtype=np.float32)
            for text in texts
        ]
        if not vectors:
            return np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32)
        return np.stack(vectors).astype(np.float32, copy=False)

    resume_embeddings = materialize(resume_texts, cached_resume)
    job_embeddings = materialize(job_texts, cached_jobs)

    artifact_specs = (
        (
            "resume",
            "resume_embeddings.npz",
            resume_texts,
            resume_embeddings,
            cached_resume,
        ),
        (
            "job_description",
            "job_description_embeddings.npz",
            job_texts,
            job_embeddings,
            cached_jobs,
        ),
    )
    artifact_metadata = {}
    for name, filename, texts, embeddings, cached in artifact_specs:
        artifact_metadata[name] = {
            "filename": filename,
            "record_ids": record_ids,
            "text_fingerprint": text_fingerprint(record_ids, texts),
        }
        if cached is None:
            np.savez_compressed(
                embeddings_dir / filename,
                record_ids=np.asarray(record_ids, dtype=str),
                text_hashes=np.asarray([text_hash(text) for text in texts], dtype=str),
                embeddings=embeddings,
            )

    output_manifest = {
        "model_name": MODEL_NAME,
        "requested_revision": MODEL_REVISION,
        "resolved_revision": model_revision,
        "sentence_transformers_version": package_version,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "embedding_normalized": False,
        "text_preprocessing": EMBEDDING_PREPROCESSING,
        "input_dataset": str(input_path),
        "record_count": len(rows),
        "artifacts": artifact_metadata,
        "unique_nonempty_texts_encoded_this_run": len(required_texts),
        "resume_embeddings_reused": cached_resume is not None,
        "job_embeddings_reused": cached_jobs is not None,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(
        json.dumps(output_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate or reuse record-aligned Sentence Transformer embeddings."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    manifest = generate_embeddings(args.input, args.output_dir, args.batch_size)
    print("Model: {}".format(manifest["model_name"]))
    print("Embedding dimensions: {}".format(manifest["embedding_dimensions"]))
    print("Records: {}".format(manifest["record_count"]))
    print(
        "Unique non-empty texts embedded this run: {}".format(
            manifest["unique_nonempty_texts_encoded_this_run"]
        )
    )
    print(
        "Resume cache reused: {}; job cache reused: {}".format(
            manifest["resume_embeddings_reused"],
            manifest["job_embeddings_reused"],
        )
    )
    print("Artifacts: {}".format(args.output_dir))


if __name__ == "__main__":
    main()
