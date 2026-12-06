from typing import Optional

from app.models.job import Job
from app.providers.job_provider import JobProvider


async def search_jobs(
    provider: JobProvider,
    query: Optional[str] = None,
    location: Optional[str] = None,
) -> list[Job]:
    return await provider.search_jobs(query=query, location=location)
