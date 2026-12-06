import re
from typing import Any


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            cleaned_key = str(key).strip().replace("_", " ").strip()
            cleaned_item = _clean_text(item)
            if cleaned_item:
                parts.append(f"{cleaned_key}: {cleaned_item}" if cleaned_key else cleaned_item)
        return "; ".join(parts)
    if isinstance(value, (list, tuple, set)):
        return "; ".join(
            cleaned
            for cleaned in (_clean_text(item) for item in value)
            if cleaned
        )
    if isinstance(value, (str, int, float)):
        text = str(value).strip()
        text = re.sub(r"\s+", " ", text)
        return text
    return ""


def _section(label: str, value: Any) -> str:
    cleaned = _clean_text(value)
    return f"{label}: {cleaned}" if cleaned else ""


def prepare_resume_text(resume: Any) -> str:
    if hasattr(resume, "model_dump"):
        resume = resume.model_dump()
    if not isinstance(resume, dict):
        return ""

    sections = (
        _section("Professional summary", resume.get("professional_summary")),
        _section("Skills", resume.get("skills")),
        _section("Education", resume.get("education")),
        _section("Experience", resume.get("experience")),
        _section("Projects", resume.get("projects")),
        _section("Certifications", resume.get("certifications")),
        _section("Additional information", resume.get("additional_information")),
    )
    return "\n".join(section for section in sections if section).strip()


def prepare_job_text(job: Any) -> str:
    if hasattr(job, "model_dump"):
        job = job.model_dump(mode="json")
    if not isinstance(job, dict):
        return ""

    sections = (
        _section("Job title", job.get("title")),
        _section("Company", job.get("company")),
        _section("Location", job.get("location")),
        _section("Job description", job.get("description")),
        _section("Responsibilities", job.get("responsibilities")),
        _section("Required skills", job.get("required_skills")),
        _section("Preferred skills", job.get("preferred_skills")),
        _section("Experience requirements", job.get("experience_requirements")),
        _section("Education requirements", job.get("education_requirements")),
        _section("Job type", job.get("job_type")),
        _section("Additional requirements", job.get("additional_requirements")),
    )
    return "\n".join(section for section in sections if section).strip()
