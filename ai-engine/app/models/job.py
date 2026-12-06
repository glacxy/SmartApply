from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, HttpUrl


class Job(BaseModel):
    job_id: str = Field(..., description="Identifier assigned by the job source")
    title: str
    company: str
    location: Optional[str] = None
    description: str
    responsibilities: Optional[str | list[str]] = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    experience_requirements: Optional[str] = None
    education_requirements: Optional[str] = None
    job_type: Optional[str] = None
    additional_requirements: Optional[str | list[str] | dict] = None
    apply_url: Optional[HttpUrl] = None
    source: str = Field(..., description="Name of the authorized job data source")
    posted_date: Optional[datetime] = None
