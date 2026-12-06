import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np

from app.models.job import Job
from app.models.resume import ResumeData
from app.services.embedding_service import EmbeddingError, generate_embedding
from app.services.text_preparation_service import (
    prepare_job_text,
    prepare_resume_text,
)
from scripts.feature_engineering.utils import (
    FeatureEngineeringError,
    FEATURE_COLUMNS,
    build_input_features,
)


ModelName = Literal["logistic_regression", "random_forest"]
CLASS_NAMES = {0: "Poor Match", 1: "Good Match"}
DEFAULT_MODEL_NAME: ModelName = "random_forest"
EXPERIMENTAL_PREDICTION_WARNING = (
    "Experimental only: this model was trained on 8 synthetic records with a "
    "2-record test set. Its probabilities are unvalidated model scores, not "
    "real-world hiring probabilities."
)
_YEARS_PATTERN = re.compile(
    r"^\s*(?:(?:minimum|min\.?|at\s+least)\s+)?"
    r"(\d+(?:\.\d+)?)\s*(?:\+|plus)?\s*"
    r"(?:years?|yrs?)?\s*(?:of\s+experience)?\s*$",
    re.IGNORECASE,
)

AI_ENGINE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATHS: dict[ModelName, Path] = {
    "logistic_regression": (
        AI_ENGINE_ROOT / "data" / "models" / "logistic_regression_pipeline.joblib"
    ),
    "random_forest": (
        AI_ENGINE_ROOT / "data" / "models" / "random_forest_pipeline.joblib"
    ),
}


class MLMatchingError(RuntimeError):
    pass


class ModelArtifactError(MLMatchingError):
    pass


class MatchingFeatureError(MLMatchingError):
    pass


@dataclass(frozen=True)
class MLMatchPrediction:
    selected_model: ModelName
    predicted_match: str
    match_probability: float
    class_probabilities: dict[str, float]
    engineered_features: dict[str, float]


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return "; ".join(str(item) for item in value if item is not None)
    return ""


def _explicit_years(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        years = float(value)
        return years if math.isfinite(years) and years >= 0 else None
    if isinstance(value, str):
        match = _YEARS_PATTERN.fullmatch(value)
        if match:
            years = float(match.group(1))
            return years if math.isfinite(years) else None
    return None


def _record_mapping(
    resume: ResumeData,
    job: Job,
) -> dict[str, Any]:
    resume_text = prepare_resume_text(resume)
    job_text = prepare_job_text(job)
    if not resume_text:
        raise MatchingFeatureError("Candidate resume has no usable text.")
    if not job_text:
        raise MatchingFeatureError("Job description has no usable text.")

    education_context = " ".join(
        value
        for value in (job.education_requirements or "", job.description)
        if value.strip()
    )
    return {
        "candidate_skills": _as_text(resume.skills),
        "required_skills": _as_text(job.required_skills),
        "experience": _explicit_years(resume.experience),
        "required_experience": _explicit_years(job.experience_requirements),
        "education": _as_text(resume.education),
        "job_description": education_context,
        "resume_text": resume_text,
        "job_text": job_text,
    }


class MLMatchingService:
    """Loads existing trained pipelines and applies the shared feature builder."""

    def __init__(
        self,
        model_paths: Mapping[str, str | Path] | None = None,
        embedder: Callable[[str], Sequence[float]] = generate_embedding,
    ) -> None:
        self.model_paths = {
            name: Path(path)
            for name, path in (
                DEFAULT_MODEL_PATHS if model_paths is None else model_paths
            ).items()
        }
        self.embedder = embedder
        self._models: dict[str, Any] = {}

    def _model_path(self, model_name: ModelName) -> Path:
        if model_name not in DEFAULT_MODEL_PATHS:
            raise ValueError(
                "model_name must be 'logistic_regression' or 'random_forest'."
            )
        path = self.model_paths.get(model_name)
        if path is None:
            raise ModelArtifactError(
                "No trained artifact is configured for the selected model."
            )
        return path

    def _load_model(self, model_name: ModelName) -> Any:
        if model_name in self._models:
            return self._models[model_name]

        model_path = self._model_path(model_name)
        if not model_path.is_file():
            raise ModelArtifactError(
                "The trained {} model artifact is unavailable.".format(model_name)
            )
        try:
            pipeline = joblib.load(model_path)
        except Exception as exc:
            raise ModelArtifactError(
                "The trained {} model artifact could not be loaded.".format(
                    model_name
                )
            ) from exc

        feature_columns = tuple(getattr(pipeline, "feature_columns_", ()))
        if feature_columns != FEATURE_COLUMNS:
            raise ModelArtifactError(
                "The trained model artifact has an incompatible feature order."
            )
        metadata = getattr(pipeline, "model_metadata_", None)
        if (
            not isinstance(metadata, dict)
            or metadata.get("feature_columns") != list(FEATURE_COLUMNS)
            or metadata.get("target_column") != "matching_label"
        ):
            raise ModelArtifactError(
                "The trained model artifact has incompatible training metadata."
            )
        if not callable(getattr(pipeline, "predict", None)):
            raise ModelArtifactError("The trained model artifact is invalid.")

        self._models[model_name] = pipeline
        return pipeline

    def predict(
        self,
        candidate_id: str,
        resume: ResumeData,
        job: Job,
        model_name: ModelName = DEFAULT_MODEL_NAME,
    ) -> MLMatchPrediction:
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise MatchingFeatureError("candidate_id must not be blank.")
        if not isinstance(resume, ResumeData) or not isinstance(job, Job):
            raise MatchingFeatureError(
                "Prediction requires a structured ResumeData and Job record."
            )

        pipeline = self._load_model(model_name)
        record = _record_mapping(resume, job)
        try:
            resume_embedding = self.embedder(record["resume_text"])
            job_embedding = self.embedder(record["job_text"])
            features = build_input_features(
                {
                    "candidate_skills": record["candidate_skills"],
                    "required_skills": record["required_skills"],
                    "experience": record["experience"],
                    "required_experience": record["required_experience"],
                    "education": record["education"],
                    "job_description": record["job_description"],
                },
                "{}::{}".format(candidate_id.strip(), job.job_id),
                np.asarray(resume_embedding, dtype=np.float64),
                np.asarray(job_embedding, dtype=np.float64),
            )
        except (
            EmbeddingError,
            FeatureEngineeringError,
            TypeError,
            ValueError,
        ) as exc:
            raise MatchingFeatureError(
                "Could not generate the required matching features."
            ) from exc

        ordered_features = {name: float(features[name]) for name in FEATURE_COLUMNS}
        sample = np.asarray(
            [[ordered_features[name] for name in FEATURE_COLUMNS]],
            dtype=np.float64,
        )
        try:
            predicted_class = int(pipeline.predict(sample)[0])
            classifier = pipeline.named_steps["classifier"]
            classes = [int(value) for value in classifier.classes_]
            probability_method = getattr(pipeline, "predict_proba", None)
            if not callable(probability_method):
                raise ModelArtifactError(
                    "The trained model does not provide class probabilities."
                )
            probabilities = probability_method(sample)[0]
            class_probabilities = {
                CLASS_NAMES[class_label]: float(probability)
                for class_label, probability in zip(classes, probabilities)
                if class_label in CLASS_NAMES
            }
        except ModelArtifactError:
            raise
        except (
            AttributeError,
            IndexError,
            KeyError,
            OverflowError,
            TypeError,
            ValueError,
        ) as exc:
            raise MLMatchingError("The trained model prediction failed.") from exc

        if predicted_class not in CLASS_NAMES or set(class_probabilities) != set(
            CLASS_NAMES.values()
        ):
            raise ModelArtifactError(
                "The trained model returned unsupported classes."
            )
        if any(
            not math.isfinite(probability) or not 0.0 <= probability <= 1.0
            for probability in class_probabilities.values()
        ):
            raise MLMatchingError(
                "The trained model returned an invalid class probability."
            )
        return MLMatchPrediction(
            selected_model=model_name,
            predicted_match=CLASS_NAMES[predicted_class],
            match_probability=class_probabilities["Good Match"],
            class_probabilities=class_probabilities,
            engineered_features=ordered_features,
        )