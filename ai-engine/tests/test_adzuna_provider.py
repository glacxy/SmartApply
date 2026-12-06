import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

from app.providers.adzuna_provider import AdzunaJobProvider
from app.providers.job_provider import (
    JobProviderNotConfiguredError,
    JobProviderRequestError,
    JobProviderResponseError,
    JobProviderTimeoutError,
)


class AdzunaJobProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_maps_results_and_sends_query_and_location(self):
        response_body = {
            "results": [
                {
                    "id": "job-123",
                    "title": "Python Developer",
                    "company": {"display_name": "Example Company"},
                    "location": {"display_name": "London"},
                    "description": "Build backend services.",
                    "contract_time": "full_time",
                    "contract_type": "permanent",
                    "redirect_url": "https://example.com/apply/job-123",
                    "created": "2026-01-02T03:04:05Z",
                },
                {"id": "incomplete", "title": "Missing required fields"},
            ]
        }
        with patch.dict(
            os.environ,
            {
                "ADZUNA_APP_ID": "test-app-id",
                "ADZUNA_APP_KEY": "test-app-key",
                "ADZUNA_COUNTRY": "gb",
            },
        ):
            with patch(
                "app.providers.adzuna_provider.urlopen",
                return_value=io.BytesIO(json.dumps(response_body).encode("utf-8")),
            ) as mocked_urlopen:
                jobs = await AdzunaJobProvider().search_jobs(
                    query="Python Developer",
                    location="London",
                )

        self.assertEqual(len(jobs), 1)
        job = jobs[0]
        self.assertEqual(job.job_id, "job-123")
        self.assertEqual(job.company, "Example Company")
        self.assertEqual(job.location, "London")
        self.assertEqual(job.required_skills, [])
        self.assertIsNone(job.experience_requirements)
        self.assertEqual(job.job_type, "full_time / permanent")
        self.assertEqual(job.source, "Adzuna")
        self.assertIsNotNone(job.posted_date)
        self.assertEqual(str(job.apply_url), "https://example.com/apply/job-123")

        request = mocked_urlopen.call_args.args[0]
        parsed_url = urlparse(request.full_url)
        params = parse_qs(parsed_url.query)
        self.assertEqual(
            parsed_url.path,
            "/v1/api/jobs/gb/search/1",
        )
        self.assertEqual(params["what"], ["Python Developer"])
        self.assertEqual(params["where"], ["London"])
        self.assertEqual(params["results_per_page"], ["20"])
        self.assertEqual(params["content-type"], ["application/json"])
        self.assertEqual(request.get_header("Accept"), "application/json")

    async def test_missing_credentials_raise_configuration_error(self):
        with patch.dict(
            os.environ,
            {"ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": ""},
        ):
            with self.assertRaises(JobProviderNotConfiguredError):
                await AdzunaJobProvider().search_jobs(query="Python")

    async def test_empty_results_return_empty_list(self):
        with patch.dict(
            os.environ,
            {"ADZUNA_APP_ID": "test-app-id", "ADZUNA_APP_KEY": "test-app-key"},
        ):
            with patch(
                "app.providers.adzuna_provider.urlopen",
                return_value=io.BytesIO(b'{"results": []}'),
            ):
                jobs = await AdzunaJobProvider().search_jobs()

        self.assertEqual(jobs, [])

    def test_invalid_optional_date_does_not_discard_apply_url(self):
        job = AdzunaJobProvider()._map_job(
            {
                "id": "job-456",
                "title": "Python Developer",
                "company": {"display_name": "Example Company"},
                "description": "Build backend services.",
                "redirect_url": "https://example.com/apply/job-456",
                "created": "not-a-date",
            }
        )

        self.assertIsNotNone(job)
        self.assertIsNone(job.posted_date)
        self.assertEqual(str(job.apply_url), "https://example.com/apply/job-456")

    def test_request_errors_and_invalid_json_are_reported(self):
        provider = AdzunaJobProvider()
        with self.subTest("HTTP error"):
            with patch(
                "app.providers.adzuna_provider.urlopen",
                side_effect=HTTPError(
                    "https://example.invalid/?app_key=secret",
                    429,
                    "Too Many Requests",
                    {},
                    io.BytesIO(b"secret"),
                ),
            ):
                with self.assertRaisesRegex(
                    JobProviderRequestError,
                    "HTTP 429",
                ) as context:
                    provider._request_json("https://example.invalid/")
                self.assertNotIn("secret", str(context.exception))

        with self.subTest("timeout"):
            with patch(
                "app.providers.adzuna_provider.urlopen",
                side_effect=URLError(TimeoutError()),
            ):
                with self.assertRaises(JobProviderTimeoutError):
                    provider._request_json("https://example.invalid/")

        with self.subTest("network error"):
            with patch(
                "app.providers.adzuna_provider.urlopen",
                side_effect=URLError("connection failed"),
            ):
                with self.assertRaisesRegex(
                    JobProviderRequestError,
                    "Could not connect",
                ):
                    provider._request_json("https://example.invalid/")

        with self.subTest("invalid JSON"):
            with patch(
                "app.providers.adzuna_provider.urlopen",
                return_value=io.BytesIO(b"not-json"),
            ):
                with self.assertRaises(JobProviderResponseError):
                    provider._request_json("https://example.invalid/")


if __name__ == "__main__":
    unittest.main()
