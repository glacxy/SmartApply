import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from app.models.job import Job
from app.models.resume import ResumeData
from app.services.text_preparation_service import (
    prepare_job_text,
    prepare_resume_text,
)


class DocumentPreparationError(ValueError):
    """Raised when a source record cannot produce a valid prepared document."""


class PreparedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    source_type: Literal["resume", "job"]
    candidate_id: str | None = None
    job_id: str | None = None
    title: str
    content: str
    metadata: dict[str, Any]
    source: dict[str, Any]

    @model_validator(mode="after")
    def validate_source_identifier(self) -> "PreparedDocument":
        if self.source_type == "resume":
            valid_identifier = bool(self.candidate_id) and self.job_id is None
        else:
            valid_identifier = bool(self.job_id) and self.candidate_id is None
        if not valid_identifier:
            raise ValueError(
                "A prepared document must have only the identifier matching "
                "its source_type."
            )
        if not self.content.strip():
            raise ValueError("Prepared document content must not be empty.")
        return self


RESUME_METADATA_FIELDS = (
    "professional_summary",
    "skills",
    "education",
    "experience",
    "projects",
    "certifications",
    "additional_information",
)

JOB_METADATA_FIELDS = (
    "company",
    "location",
    "responsibilities",
    "required_skills",
    "preferred_skills",
    "experience_requirements",
    "education_requirements",
    "job_type",
    "additional_requirements",
    "posted_date",
)


def clean_document_text(value: str) -> str:
    """Normalize whitespace and control noise without stripping meaningful terms."""
    if not isinstance(value, str):
        raise DocumentPreparationError("Document content must be text.")

    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\u00ad", "")
    text = "".join(
        character
        for character in text
        if character in "\n\t" or character.isprintable()
    )
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_value(value: Any) -> Any:
    if isinstance(value, str):
        return clean_document_text(value)
    if isinstance(value, list):
        return [_clean_value(item) for item in value]
    if isinstance(value, tuple):
        return [_clean_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _clean_value(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise DocumentPreparationError(
        "Metadata values must be JSON-compatible; unsupported value type "
        "'{}'.".format(type(value).__name__)
    )


def _clean_mapping(value: Mapping[str, Any], description: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise DocumentPreparationError(
            "{} must be a mapping.".format(description)
        )
    cleaned = _clean_value(dict(value))
    try:
        json.dumps(cleaned, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DocumentPreparationError(
            "{} must contain finite JSON-compatible values.".format(description)
        ) from exc
    return cleaned


def _require_identifier(value: Any, description: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DocumentPreparationError(
            "{} must be a non-empty string.".format(description)
        )
    return value.strip()


def _validation_summary(error: ValidationError) -> str:
    issues = []
    for item in error.errors(include_input=False, include_url=False):
        location = ".".join(str(part) for part in item["loc"]) or "<root>"
        issues.append("{} ({})".format(location, item["type"]))
    return "; ".join(issues) or "invalid structured input"


def _create_document_id(source_type: str, identity: str) -> str:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return "{}-{}".format(source_type, digest)


def _validate_resume(resume: ResumeData | Mapping[str, Any]) -> ResumeData:
    if isinstance(resume, ResumeData):
        return resume
    if not isinstance(resume, Mapping):
        raise DocumentPreparationError(
            "Resume input must be a ResumeData model or a structured mapping."
        )
    try:
        return ResumeData.model_validate(dict(resume))
    except ValidationError as exc:
        raise DocumentPreparationError(
            "Resume input does not match the ResumeData schema: {}".format(
                _validation_summary(exc)
            )
        ) from exc


def prepare_resume_document(
    candidate_id: str,
    resume: ResumeData | Mapping[str, Any],
    provenance: Mapping[str, Any] | None = None,
) -> PreparedDocument:
    candidate_id = _require_identifier(candidate_id, "candidate_id")
    resume_data = _validate_resume(resume)
    content = clean_document_text(prepare_resume_text(resume_data))
    if not content:
        raise DocumentPreparationError(
            "Resume has no usable summary, skills, education, experience, "
            "projects, certifications, or additional information."
        )

    source_provenance = (
        _clean_mapping(provenance, "Resume provenance")
        if provenance is not None
        else {}
    )
    source_reference = source_provenance.get("source_reference")
    identity = candidate_id
    if isinstance(source_reference, str) and source_reference.strip():
        identity = "{}\0{}".format(candidate_id, source_reference.strip())

    resume_values = resume_data.model_dump(mode="json")
    metadata = _clean_mapping(
        {
            field: resume_values[field]
            for field in RESUME_METADATA_FIELDS
        },
        "Resume metadata",
    )

    return PreparedDocument(
        document_id=_create_document_id("resume", identity),
        source_type="resume",
        candidate_id=candidate_id,
        title="Resume",
        content=content,
        metadata=metadata,
        source={
            "source_system": "SmartApply",
            "record_origin": "structured_resume_input",
            "provenance": source_provenance,
        },
    )


def _validate_job(job: Job | Mapping[str, Any]) -> Job:
    if isinstance(job, Job):
        return job
    if not isinstance(job, Mapping):
        raise DocumentPreparationError(
            "Job input must be a Job model or a structured mapping."
        )
    try:
        return Job.model_validate(dict(job))
    except ValidationError as exc:
        raise DocumentPreparationError(
            "Job input does not match the Job schema: {}".format(
                _validation_summary(exc)
            )
        ) from exc


def prepare_job_document(job: Job | Mapping[str, Any]) -> PreparedDocument:
    job_data = _validate_job(job)
    job_id = _require_identifier(job_data.job_id, "job_id")
    provider = _require_identifier(job_data.source, "job source")
    title = clean_document_text(job_data.title)
    company = clean_document_text(job_data.company)
    description = clean_document_text(job_data.description)
    if not title:
        raise DocumentPreparationError("Job has no usable title.")
    if not company:
        raise DocumentPreparationError("Job has no usable company.")
    if not description:
        raise DocumentPreparationError("Job has no usable description.")

    content = clean_document_text(prepare_job_text(job_data))
    if not content:
        raise DocumentPreparationError("Job has no usable content.")

    job_values = job_data.model_dump(mode="json")
    metadata = _clean_mapping(
        {field: job_values[field] for field in JOB_METADATA_FIELDS},
        "Job metadata",
    )
    source: dict[str, Any] = {
        "provider": provider,
        "source_record_id": job_id,
    }
    if job_data.apply_url is not None:
        source["source_url"] = str(job_data.apply_url)

    return PreparedDocument(
        document_id=_create_document_id(
            "job",
            "{}\0{}".format(provider, job_id),
        ),
        source_type="job",
        job_id=job_id,
        title=title,
        content=content,
        metadata=metadata,
        source=_clean_mapping(source, "Job provenance"),
    )


def prepare_documents(
    resumes: Iterable[Mapping[str, Any]] = (),
    jobs: Iterable[Job | Mapping[str, Any]] = (),
) -> list[PreparedDocument]:
    documents: list[PreparedDocument] = []
    for index, record in enumerate(resumes):
        if not isinstance(record, Mapping):
            raise DocumentPreparationError(
                "Resume record at index {} must be a mapping.".format(index)
            )
        try:
            documents.append(
                prepare_resume_document(
                    candidate_id=record.get("candidate_id"),
                    resume=record.get("resume"),
                    provenance=record.get("provenance"),
                )
            )
        except DocumentPreparationError as exc:
            raise DocumentPreparationError(
                "Resume record at index {}: {}".format(index, exc)
            ) from exc

    for index, job in enumerate(jobs):
        try:
            documents.append(prepare_job_document(job))
        except DocumentPreparationError as exc:
            raise DocumentPreparationError(
                "Job record at index {}: {}".format(index, exc)
            ) from exc

    validate_unique_document_ids(documents)
    return documents


def validate_unique_document_ids(
    documents: Iterable[PreparedDocument],
) -> None:
    seen: set[str] = set()
    for document in documents:
        if document.document_id in seen:
            raise DocumentPreparationError(
                "Duplicate document_id '{}' was generated.".format(
                    document.document_id
                )
            )
        seen.add(document.document_id)


def write_prepared_documents(
    documents: Iterable[PreparedDocument],
    output_path: str | Path,
) -> Path:
    prepared_documents = list(documents)
    validate_unique_document_ids(prepared_documents)
    output_file = Path(output_path)
    payload = [
        document.model_dump(mode="json", exclude_none=True)
        for document in prepared_documents
    ]
    try:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as exc:
        raise DocumentPreparationError(
            "Could not write prepared documents to '{}': {}".format(
                output_file, exc
            )
        ) from exc
    return output_file
