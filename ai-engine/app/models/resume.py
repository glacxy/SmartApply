from typing import Optional

from pydantic import BaseModel, Field


class ResumeData(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    professional_summary: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    education: Optional[str | list[str]] = None
    experience: Optional[str | list[str]] = None
    projects: Optional[str | list[str]] = None
    certifications: Optional[str | list[str]] = None
    additional_information: Optional[str | list[str] | dict] = None


class ResumeUploadResponse(BaseModel):
    filename: Optional[str] = None
    resume: ResumeData
