import csv
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional

import numpy as np

from scripts.dataset.common import AI_ENGINE_ROOT, clean_text


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "main"
EMBEDDING_DIMENSIONS = 384
EMBEDDING_PREPROCESSING = "NFKC normalization; control-character removal; whitespace collapse"

DEFAULT_INPUT_PATH = AI_ENGINE_ROOT / "data" / "ml" / "resume_job_matches.csv"
DEFAULT_EMBEDDINGS_DIR = AI_ENGINE_ROOT / "data" / "embeddings"
DEFAULT_FEATURES_PATH = AI_ENGINE_ROOT / "data" / "processed" / "feature_dataset.csv"
DEFAULT_VALIDATION_REPORT = (
    AI_ENGINE_ROOT / "data" / "processed" / "feature_validation_report.json"
)

FEATURE_COLUMNS = (
    "semantic_similarity",
    "skills_overlap",
    "required_skills_coverage",
    "experience_difference",
    "experience_available",
    "education_match",
    "education_available",
)
MODEL_FEATURE_COLUMNS = FEATURE_COLUMNS
OUTPUT_COLUMNS = ("record_id",) + FEATURE_COLUMNS + ("matching_label",)
RAW_TEXT_COLUMNS = {"resume_text", "job_description"}
TARGET_COLUMN = "matching_label"
UNKNOWN_EXPERIENCE_SENTINEL = -1.0

SKILL_ALIASES = {
    "js": "javascript",
    "javascript": "javascript",
    "reactjs": "react",
    "react": "react",
    "nodejs": "node.js",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "restapi": "rest api",
    "restapis": "rest api",
    "sklearn": "scikit-learn",
    "scikitlearn": "scikit-learn",
    "csharp": "c#",
    "cpp": "c++",
}

EDUCATION_LEVEL_PATTERNS = (
    (5, re.compile(r"\b(ph\.?\s*d\.?|doctorate|doctoral)\b", re.IGNORECASE)),
    (
        4,
        re.compile(
            r"\b(master(?:'s)?|m\.?\s*sc\.?|m\.?\s*tech\.?|m\.?\s*b\.?\s*a\.?|m\.?\s*s\.?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        3,
        re.compile(
            r"\b(bachelor(?:'s)?|b\.?\s*sc\.?|b\.?\s*tech\.?|b\.?\s*e\.?|b\.?\s*a\.?|b\.?\s*s\.?)\b",
            re.IGNORECASE,
        ),
    ),
    (2, re.compile(r"\b(associate(?:'s)?|diploma)\b", re.IGNORECASE)),
    (1, re.compile(r"\b(high school|secondary school)\b", re.IGNORECASE)),
)

EDUCATION_TERMS = re.compile(
    r"\b(education|degree|qualification|graduate|graduation|diploma)\b",
    re.IGNORECASE,
)


class FeatureEngineeringError(ValueError):
    pass


def build_record_ids(rows: list[dict[str, str]]) -> list[str]:
    record_ids = []
    seen = set()
    for row_number, row in enumerate(rows, start=2):
        candidate_id = clean_text(row.get("candidate_id", ""))
        job_id = clean_text(row.get("job_id", ""))
        if not candidate_id or not job_id:
            raise FeatureEngineeringError(
                "Input row {} is missing candidate_id or job_id.".format(row_number)
            )
        record_id = "{}::{}".format(candidate_id, job_id)
        if record_id in seen:
            raise FeatureEngineeringError(
                "Input contains a duplicate candidate/job pair at row {}: {}.".format(
                    row_number, record_id
                )
            )
        seen.add(record_id)
        record_ids.append(record_id)
    return record_ids


def normalize_embedding_text(value: Any) -> str:
    return clean_text(value)


def normalize_skill(value: Any) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    compact = re.sub(r"[\s._-]+", "", normalized)
    return SKILL_ALIASES.get(compact, normalized)


def normalize_skill_set(value: Any) -> set[str]:
    skills = set()
    for entry in str(value or "").split(";"):
        skill = normalize_skill(entry)
        if skill:
            skills.add(skill)
    return skills


def skill_features(candidate_value: Any, required_value: Any) -> dict[str, float]:
    candidate_skills = normalize_skill_set(candidate_value)
    required_skills = normalize_skill_set(required_value)
    intersection_size = len(candidate_skills & required_skills)
    union_size = len(candidate_skills | required_skills)
    skills_overlap = intersection_size / union_size if union_size else 0.0
    required_coverage = (
        intersection_size / len(required_skills) if required_skills else 0.0
    )
    return {
        "skills_overlap": skills_overlap,
        "required_skills_coverage": required_coverage,
    }


def parse_years(value: Any, field_name: str, record_id: str) -> Optional[float]:
    text = clean_text(value)
    if not text:
        return None
    try:
        years = float(text)
    except ValueError as exc:
        raise FeatureEngineeringError(
            "Record {} has invalid {} value {!r}; expected non-negative years.".format(
                record_id, field_name, text
            )
        ) from exc
    if not math.isfinite(years) or years < 0:
        raise FeatureEngineeringError(
            "Record {} has invalid {} value {!r}; expected finite non-negative years.".format(
                record_id, field_name, text
            )
        )
    return years


def experience_features(row: dict[str, Any], record_id: str) -> dict[str, float]:
    candidate_years = parse_years(row.get("experience"), "experience", record_id)
    required_years = parse_years(
        row.get("required_experience"), "required_experience", record_id
    )
    if candidate_years is None or required_years is None:
        return {
            "experience_difference": UNKNOWN_EXPERIENCE_SENTINEL,
            "experience_available": 0.0,
        }
    return {
        "experience_difference": candidate_years - required_years,
        "experience_available": 1.0,
    }


def education_levels(value: Any) -> list[int]:
    text = unicodedata.normalize("NFKC", clean_text(value))
    return [
        level
        for level, pattern in EDUCATION_LEVEL_PATTERNS
        if pattern.search(text)
    ]


def education_features(
    candidate_education: Any,
    job_description: Any,
) -> dict[str, float]:
    description = clean_text(job_description)
    if not description:
        return {"education_match": -1.0, "education_available": 0.0}

    required_levels = education_levels(description)
    if not required_levels:
        if EDUCATION_TERMS.search(description):
            return {"education_match": -1.0, "education_available": 0.0}
        return {"education_match": 1.0, "education_available": 1.0}

    candidate_levels = education_levels(candidate_education)
    if not candidate_levels:
        return {"education_match": -1.0, "education_available": 0.0}

    minimum_required_level = min(required_levels)
    highest_candidate_level = max(candidate_levels)
    return {
        "education_match": float(highest_candidate_level >= minimum_required_level),
        "education_available": 1.0,
    }


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_vector = np.asarray(left, dtype=np.float64).reshape(-1)
    right_vector = np.asarray(right, dtype=np.float64).reshape(-1)
    if left_vector.shape != right_vector.shape:
        raise FeatureEngineeringError(
            "Resume and job embeddings have different dimensions: {} vs {}.".format(
                left_vector.size, right_vector.size
            )
        )
    if not np.isfinite(left_vector).all() or not np.isfinite(right_vector).all():
        raise FeatureEngineeringError("Embedding vectors contain non-finite values.")

    left_norm = float(np.linalg.norm(left_vector))
    right_norm = float(np.linalg.norm(right_vector))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0

    similarity = float(np.dot(left_vector, right_vector) / (left_norm * right_norm))
    if not math.isfinite(similarity):
        raise FeatureEngineeringError("Cosine similarity is not finite.")
    if similarity < -1.000001 or similarity > 1.000001:
        raise FeatureEngineeringError(
            "Cosine similarity is outside [-1, 1]: {!r}.".format(similarity)
        )
    return max(-1.0, min(1.0, similarity))


def build_input_features(
    row: dict[str, Any],
    record_id: str,
    resume_embedding: np.ndarray,
    job_embedding: np.ndarray,
) -> dict[str, float]:
    features = {
        "semantic_similarity": cosine_similarity(resume_embedding, job_embedding),
    }
    features.update(
        skill_features(row.get("candidate_skills"), row.get("required_skills"))
    )
    features.update(experience_features(row, record_id))
    features.update(
        education_features(row.get("education"), row.get("job_description"))
    )
    return features


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def text_fingerprint(record_ids: list[str], texts: list[str]) -> str:
    payload = json.dumps(
        list(zip(record_ids, texts)),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_embeddings(
    embeddings_dir: Path,
    expected_record_ids: list[str],
    expected_resume_texts: list[str],
    expected_job_texts: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    manifest_path = embeddings_dir / "embedding_metadata.json"
    if not manifest_path.is_file():
        raise FeatureEngineeringError(
            "Embedding metadata is missing: {}. Run generate_embeddings first.".format(
                manifest_path
            )
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FeatureEngineeringError(
            "Embedding metadata JSON is invalid: {}.".format(manifest_path)
        ) from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("model_name") != MODEL_NAME
        or manifest.get("requested_revision") != MODEL_REVISION
        or manifest.get("embedding_dimensions") != EMBEDDING_DIMENSIONS
    ):
        raise FeatureEngineeringError(
            "Embedding metadata does not match the required model and dimension."
        )

    artifact_specs = (
        (
            "resume",
            "resume_embeddings.npz",
            expected_resume_texts,
        ),
        (
            "job_description",
            "job_description_embeddings.npz",
            expected_job_texts,
        ),
    )
    loaded = []
    artifacts_metadata = manifest.get("artifacts")
    if not isinstance(artifacts_metadata, dict):
        raise FeatureEngineeringError("Embedding metadata has no artifact mapping.")
    for name, filename, expected_texts in artifact_specs:
        path = embeddings_dir / filename
        if not path.is_file():
            raise FeatureEngineeringError(
                "Embedding artifact is missing: {}. Run generate_embeddings first.".format(
                    path
                )
            )
        metadata = artifacts_metadata.get(name)
        if (
            not isinstance(metadata, dict)
            or metadata.get("filename") != filename
            or metadata.get("record_ids") != expected_record_ids
            or metadata.get("text_fingerprint")
            != text_fingerprint(expected_record_ids, expected_texts)
        ):
            raise FeatureEngineeringError(
                "Embedding metadata for {} does not match the input record IDs/text. "
                "Run generate_embeddings again.".format(name)
            )
        with np.load(path, allow_pickle=False) as artifact:
            if not {"record_ids", "embeddings", "text_hashes"}.issubset(artifact.files):
                raise FeatureEngineeringError(
                    "Embedding artifact {} is missing required arrays.".format(path)
                )
            record_ids = artifact["record_ids"].astype(str).tolist()
            text_hashes = artifact["text_hashes"].astype(str).tolist()
            embeddings = np.asarray(artifact["embeddings"], dtype=np.float32)
            if record_ids != expected_record_ids:
                raise FeatureEngineeringError(
                    "Embedding record IDs in {} do not match the input CSV order.".format(
                        path
                    )
                )
            if text_hashes != [text_hash(text) for text in expected_texts]:
                raise FeatureEngineeringError(
                    "Embedding text fingerprints in {} do not match the current CSV.".format(
                        path
                    )
                )
            if embeddings.shape != (len(expected_record_ids), EMBEDDING_DIMENSIONS):
                raise FeatureEngineeringError(
                    "Embedding artifact {} has shape {}; expected ({}, {}).".format(
                        path,
                        embeddings.shape,
                        len(expected_record_ids),
                        EMBEDDING_DIMENSIONS,
                    )
                )
            if not np.isfinite(embeddings).all():
                raise FeatureEngineeringError(
                    "Embedding artifact {} contains non-finite values.".format(path)
                )
            loaded.append(embeddings)
    return loaded[0], loaded[1]


def write_feature_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {column: row.get(column, "") for column in OUTPUT_COLUMNS}
            for row in rows
        )
