from collections.abc import Callable, Mapping
import inspect
from typing import Any

from app.models.job import Job
from app.models.resume import ResumeData
from pydantic import ValidationError


class MatchingRecordError(RuntimeError):
    pass


class MatchingRecordNotFound(MatchingRecordError):
    pass


class MatchingRecordLookupUnavailable(MatchingRecordError):
    pass


class MatchingRecordInvalid(MatchingRecordError):
    pass


CandidateLookup = Callable[[str], Any]
JobLookup = Callable[[str], Any]


class MatchingRecordService:
    """Boundary for resolving persisted candidate and job records by ID."""

    def __init__(
        self,
        candidate_lookup: CandidateLookup | None = None,
        job_lookup: JobLookup | None = None,
    ) -> None:
        self.candidate_lookup = candidate_lookup
        self.job_lookup = job_lookup

    async def get_candidate(self, candidate_id: str) -> ResumeData:
        if self.candidate_lookup is None:
            raise MatchingRecordLookupUnavailable(
                "Candidate record lookup is not configured."
            )
        resume = self.candidate_lookup(candidate_id)
        if inspect.isawaitable(resume):
            resume = await resume
        if resume is None:
            raise MatchingRecordNotFound("Candidate was not found.")
        if isinstance(resume, ResumeData):
            return resume
        if not isinstance(resume, Mapping):
            raise MatchingRecordInvalid("The candidate record is invalid.")
        try:
            return ResumeData.model_validate(dict(resume))
        except ValidationError as exc:
            raise MatchingRecordInvalid(
                "The candidate record is invalid."
            ) from exc

    async def get_job(self, job_id: str) -> Job:
        if self.job_lookup is None:
            raise MatchingRecordLookupUnavailable(
                "Job record lookup is not configured."
            )
        job = self.job_lookup(job_id)
        if inspect.isawaitable(job):
            job = await job
        if job is None:
            raise MatchingRecordNotFound("Job was not found.")
        if isinstance(job, Job):
            return job
        if not isinstance(job, Mapping):
            raise MatchingRecordInvalid("The job record is invalid.")
        try:
            return Job.model_validate(dict(job))
        except ValidationError as exc:
            raise MatchingRecordInvalid("The job record is invalid.") from exc