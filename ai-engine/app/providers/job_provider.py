from typing import Optional, Protocol

from app.models.job import Job


class JobProvider(Protocol):
    async def search_jobs(
        self,
        query: Optional[str] = None,
        location: Optional[str] = None,
    ) -> list[Job]:
        """Return jobs from one configured, authorized source."""
        ...


class JobProviderError(RuntimeError):
    pass


class JobProviderConfigurationError(JobProviderError):
    pass


class JobProviderNotConfiguredError(JobProviderConfigurationError):
    pass


class JobProviderTimeoutError(JobProviderError):
    pass


class JobProviderRequestError(JobProviderError):
    pass


class JobProviderResponseError(JobProviderRequestError):
    pass


def get_job_provider() -> JobProvider:
    from app.providers.adzuna_provider import AdzunaJobProvider

    return AdzunaJobProvider()
