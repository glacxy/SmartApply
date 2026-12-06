import asyncio
import json
import logging
import os
import re
import socket
from datetime import datetime
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from pydantic import HttpUrl, TypeAdapter, ValidationError

from app.models.job import Job
from app.providers.job_provider import (
    JobProviderNotConfiguredError,
    JobProviderRequestError,
    JobProviderResponseError,
    JobProviderTimeoutError,
)

load_dotenv()

logger = logging.getLogger(__name__)
HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)


class AdzunaJobProvider:
    BASE_URL = "https://api.adzuna.com/v1/api/jobs"
    RESULTS_PER_PAGE = 20
    TIMEOUT_SECONDS = 10

    async def search_jobs(
        self,
        query: Optional[str] = None,
        location: Optional[str] = None,
    ) -> list[Job]:
        app_id = os.getenv("ADZUNA_APP_ID", "").strip()
        app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
        if not app_id or not app_key:
            raise JobProviderNotConfiguredError(
                "Adzuna is not configured. Set ADZUNA_APP_ID and ADZUNA_APP_KEY "
                "in the environment or local .env file."
            )

        country = os.getenv("ADZUNA_COUNTRY", "in").strip().lower()
        if not re.fullmatch(r"[a-z]{2}", country):
            raise JobProviderNotConfiguredError(
                "ADZUNA_COUNTRY must be a two-letter country code, such as gb."
            )

        params = {
            "app_id": app_id,
            "app_key": app_key,
            "results_per_page": str(self.RESULTS_PER_PAGE),
            "content-type": "application/json",
        }
        if query and query.strip():
            params["what"] = query.strip()
        if location and location.strip():
            params["where"] = location.strip()

        url = "{}/{}/search/1?{}".format(
            self.BASE_URL,
            country,
            urlencode(params),
        )
        response_data = await asyncio.to_thread(self._request_json, url)
        return self._map_results(response_data)

    def _request_json(self, url: str) -> dict[str, Any]:
        request = Request(url, headers={"Accept": "application/json"})
        try:
            with urlopen(request, timeout=self.TIMEOUT_SECONDS) as response:
                body = response.read()
        except HTTPError as exc:
            raise JobProviderRequestError(
                "Adzuna returned HTTP {}.".format(exc.code)
            ) from None
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise JobProviderTimeoutError(
                    "The Adzuna request timed out."
                ) from None
            raise JobProviderRequestError(
                "Could not connect to the Adzuna API."
            ) from None
        except (TimeoutError, socket.timeout):
            raise JobProviderTimeoutError(
                "The Adzuna request timed out."
            ) from None
        except OSError:
            raise JobProviderRequestError(
                "Could not connect to the Adzuna API."
            ) from None

        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise JobProviderResponseError(
                "Adzuna returned an invalid JSON response."
            ) from None

        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise JobProviderResponseError(
                "Adzuna returned a response in an unexpected format."
            )
        return data

    def _map_results(self, response_data: dict[str, Any]) -> list[Job]:
        jobs = []
        for result in response_data["results"]:
            job = self._map_job(result)
            if job is not None:
                jobs.append(job)
        return jobs

    def _map_job(self, result: Any) -> Optional[Job]:
        if not isinstance(result, dict):
            logger.warning("Skipping an Adzuna result that is not an object")
            return None

        job_id = result.get("id")
        if isinstance(job_id, bool) or not isinstance(job_id, (str, int)):
            logger.warning("Skipping an Adzuna result without a valid ID")
            return None

        title = self._text(result.get("title"))
        company = self._display_name(result.get("company"))
        description = self._text(result.get("description"))
        if not title or not company or not description:
            logger.warning("Skipping an Adzuna result missing required job fields")
            return None

        contract_details = [
            value
            for value in (
                self._text(result.get("contract_time")),
                self._text(result.get("contract_type")),
            )
            if value
        ]
        job_data = {
            "job_id": str(job_id),
            "title": title,
            "company": company,
            "location": self._display_name(result.get("location")),
            "description": description,
            "required_skills": [],
            "experience_requirements": None,
            "job_type": " / ".join(contract_details) or None,
            "apply_url": self._http_url(result.get("redirect_url")),
            "source": "Adzuna",
            "posted_date": self._posted_date(result.get("created")),
        }

        try:
            return Job.model_validate(job_data)
        except ValidationError:
            logger.warning("Skipping an invalid Adzuna job result")
            return None

    @staticmethod
    def _text(value: Any) -> Optional[str]:
        if not isinstance(value, str):
            return None
        cleaned_value = value.strip()
        return cleaned_value or None

    @classmethod
    def _http_url(cls, value: Any) -> Optional[HttpUrl]:
        text = cls._text(value)
        if text is None:
            return None
        try:
            return HTTP_URL_ADAPTER.validate_python(text)
        except ValidationError:
            return None

    @classmethod
    def _posted_date(cls, value: Any) -> Optional[datetime]:
        text = cls._text(value)
        if text is None:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None

    @classmethod
    def _display_name(cls, value: Any) -> Optional[str]:
        if not isinstance(value, dict):
            return None
        return cls._text(value.get("display_name"))
