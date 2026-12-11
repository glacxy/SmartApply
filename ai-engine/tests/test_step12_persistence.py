import os
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.models.job import Job
from app.models.matching import MatchAnalysisResponse
from app.models.resume import ResumeData
from app.routes.jobs import get_job_provider
from app.routes.matching import get_matching_record_service, get_ml_rag_orchestrator
from app.routes.resume import get_document_ingestion_service
from app.services.document_ingestion_service import (
    DocumentIngestionError,
    DocumentIngestionService,
)
from app.services.matching_records_service import MatchingRecordService
from app.services.ml_matching_service import EXPERIMENTAL_PREDICTION_WARNING
from app.services.mongo_persistence_service import (
    MongoPersistenceService,
    PersistenceConfigurationError,
    PersistenceIntegrityError,
    PersistenceRecordNotFound,
)
from app.services.runtime_resources import get_persistence_service


def make_resume(skills=None) -> ResumeData:
    return ResumeData(
        name="Test Candidate",
        professional_summary="Backend engineer with relevant experience.",
        skills=skills if skills is not None else ["Python", "FastAPI"],
        education="Bachelor of Computer Science",
        experience="Five years of backend engineering.",
    )


def make_job(job_id="job-1") -> Job:
    return Job(
        job_id=job_id,
        title="Backend Engineer",
        company="Example Co",
        description="Build Python services and maintain APIs.",
        required_skills=["Python", "FastAPI"],
        preferred_skills=[],
        source="test-provider",
    )


def make_analysis() -> MatchAnalysisResponse:
    return MatchAnalysisResponse(
        candidate_id="candidate-1",
        job_id="job-1",
        selected_model="random_forest",
        predicted_match="Good Match",
        match_probability=0.75,
        experimental_prediction_warning=EXPERIMENTAL_PREDICTION_WARNING,
        engineered_features={
            "semantic_similarity": 0.5,
            "skills_overlap": 0.5,
            "required_skills_coverage": 0.5,
            "experience_difference": 0.0,
            "experience_available": 1.0,
            "education_match": 1.0,
            "education_available": 1.0,
        },
        resume_evidence=[],
        job_evidence=[],
        matched_skills=[],
        missing_required_skills=[],
        explanation="Evidence is insufficient.",
        explanation_generation_status="insufficient_evidence",
        source_references=[],
        retrieval_metadata={},
    )


class FakeCursor:
    def __init__(self, documents):
        self.documents = list(documents)

    def sort(self, key, direction):
        self.documents.sort(key=lambda item: item.get(key), reverse=direction < 0)
        return self

    def limit(self, count):
        self.documents = self.documents[:count]
        return self

    def __aiter__(self):
        self._iterator = iter(self.documents)
        return self

    async def __anext__(self):
        try:
            return next(self._iterator)
        except StopIteration:
            raise StopAsyncIteration


class FakeCollection:
    def __init__(self):
        self.documents = {}

    async def create_index(self, *args, **kwargs):
        return "index"

    async def find_one(self, query):
        return next(
            (
                document.copy()
                for document in self.documents.values()
                if all(document.get(key) == value for key, value in query.items())
            ),
            None,
        )

    async def replace_one(self, query, document, upsert=False):
        key = query["_id"]
        self.documents[key] = document.copy()

    async def update_one(self, query, update, upsert=False):
        existing = next(
            (
                document
                for document in self.documents.values()
                if all(document.get(key) == value for key, value in query.items())
            ),
            None,
        )
        inserted = existing is None
        if inserted and not upsert:
            return type("Result", (), {"matched_count": 0})()
        if inserted:
            existing = {"_id": query.get("_id")}
        for key, value in update.get("$setOnInsert", {}).items():
            if inserted:
                existing[key] = value
        existing.update(update.get("$set", {}))
        self.documents[existing["_id"]] = existing
        return type("Result", (), {"matched_count": 0 if inserted else 1})()

    async def insert_one(self, document):
        self.documents[document["_id"]] = document.copy()

    def find(self, query):
        return FakeCursor(
            [
                document.copy()
                for document in self.documents.values()
                if all(document.get(key) == value for key, value in query.items())
            ]
        )

    async def delete_one(self, query):
        key = query["_id"]
        existed = key in self.documents
        self.documents.pop(key, None)
        return type("Result", (), {"deleted_count": int(existed)})()


class FakeDatabase:
    def __init__(self):
        self.collections = {}

    def __getitem__(self, name):
        if name not in self.collections:
            self.collections[name] = FakeCollection()
        return self.collections[name]


class FakeMongoClient:
    def __init__(self):
        self.database = FakeDatabase()
        self.closed = False

    def __getitem__(self, name):
        return self.database

    async def close(self):
        self.closed = True


class PersistenceServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.mongo_client = FakeMongoClient()
        self.service = MongoPersistenceService(client=self.mongo_client)

    async def test_missing_mongodb_configuration_is_explicit(self):
        with patch.dict(os.environ, {"MONGODB_URI": ""}):
            service = MongoPersistenceService()
        with self.assertRaisesRegex(
            PersistenceConfigurationError,
            "MONGODB_URI",
        ):
            await service.find_resume("candidate-1")

    async def test_resume_and_job_records_resolve_for_matching(self):
        resume = await self.service.save_resume(
            "candidate-1",
            "resume.pdf",
            make_resume(),
        )
        job = await self.service.upsert_job(make_job())

        self.assertEqual(resume.candidate_id, "candidate-1")
        self.assertEqual(job.job_id, "job-1")
        self.assertEqual(
            (await self.service.find_resume_data("candidate-1")).skills,
            ["Python", "FastAPI"],
        )
        self.assertEqual(
            (await self.service.find_job_data("job-1")).title,
            "Backend Engineer",
        )
        self.assertIsNone(await self.service.find_resume_data("unknown"))

    async def test_saved_jobs_are_candidate_scoped_and_removable(self):
        await self.service.save_resume("candidate-1", "resume.pdf", make_resume())
        await self.service.save_resume("candidate-2", "resume.pdf", make_resume())
        await self.service.upsert_job(make_job())

        saved = await self.service.save_job_for_candidate("candidate-1", "job-1")
        listed = await self.service.list_saved_jobs("candidate-1")
        other_candidate = await self.service.list_saved_jobs("candidate-2")

        self.assertEqual(saved.job_id, "job-1")
        self.assertEqual([item.job_id for item in listed], ["job-1"])
        self.assertEqual(other_candidate, [])
        self.assertTrue(await self.service.remove_saved_job("candidate-1", "job-1"))
        self.assertFalse(await self.service.remove_saved_job("candidate-1", "job-1"))
        with self.assertRaises(PersistenceRecordNotFound):
            await self.service.save_job_for_candidate("unknown", "job-1")

    async def test_match_history_preserves_source_references(self):
        await self.service.save_resume("candidate-1", "resume.pdf", make_resume())
        analysis_values = make_analysis().model_dump()
        analysis_values["source_references"] = [
            {
                "chunk_id": "resume-chunk",
                "document_id": "resume-document",
                "source_type": "resume",
                "candidate_id": "candidate-1",
            }
        ]
        analysis = MatchAnalysisResponse.model_validate(
            analysis_values
        )

        saved = await self.service.save_analysis(analysis)
        history = await self.service.list_analysis_history("candidate-1")

        self.assertEqual(saved.analysis.source_references[0].chunk_id, "resume-chunk")
        self.assertEqual(history[0].analysis.source_references[0].candidate_id, "candidate-1")
        self.assertEqual(history[0].analysis.match_probability, 0.75)

    async def test_saved_job_integrity_error_is_not_silently_ignored(self):
        await self.service.save_resume("candidate-1", "resume.pdf", make_resume())
        database = self.mongo_client.database
        database["saved_jobs"].documents["stale"] = {
            "_id": "stale",
            "candidate_id": "candidate-1",
            "job_id": "missing-job",
            "saved_at": MongoPersistenceService._now(),
        }
        with self.assertRaises(PersistenceIntegrityError):
            await self.service.list_saved_jobs("candidate-1")


class FakeVectorStore:
    def __init__(self):
        self.chunks = {}

    def get_chunk_ids(self, source_type, source_id):
        key_name = "candidate_id" if source_type == "resume" else "job_id"
        return [
            chunk_id
            for chunk_id, metadata in self.chunks.items()
            if metadata[key_name] == source_id
        ]

    def upsert_chunks(self, chunks, embeddings):
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = {
                "candidate_id": chunk.candidate_id,
                "job_id": chunk.job_id,
                "text": chunk.chunk_text,
            }
        return len(chunks)

    def delete_by_ids(self, chunk_ids):
        for chunk_id in chunk_ids:
            self.chunks.pop(chunk_id, None)


class DocumentIngestionTests(unittest.TestCase):
    def test_ingestion_uses_prepared_documents_and_removes_stale_chunks(self):
        store = FakeVectorStore()
        service = DocumentIngestionService(
            store,
            embedding_generator=lambda chunks: np.zeros((len(chunks), 384)),
        )

        first_count = service.ingest_resume("candidate-1", make_resume(["Python"]))
        old_ids = set(store.chunks)
        second_count = service.ingest_resume("candidate-1", make_resume(["Java"]))

        self.assertGreater(first_count, 0)
        self.assertGreater(second_count, 0)
        self.assertTrue(old_ids.isdisjoint(store.chunks))
        self.assertTrue(all(
            metadata["candidate_id"] == "candidate-1"
            for metadata in store.chunks.values()
        ))

    def test_empty_resume_is_reported_without_creating_evidence(self):
        store = FakeVectorStore()
        service = DocumentIngestionService(store)

        with self.assertRaises(DocumentIngestionError):
            service.ingest_resume("candidate-1", ResumeData())
        self.assertEqual(store.chunks, {})

    def test_job_reingestion_is_duplicate_safe_and_uses_stable_job_id(self):
        store = FakeVectorStore()
        service = DocumentIngestionService(
            store,
            embedding_generator=lambda chunks: np.zeros((len(chunks), 384)),
        )
        job = make_job("stable-adzuna-job")

        first_count = service.ingest_job(job)
        first_ids = set(store.chunks)
        second_count = service.ingest_job(job)

        self.assertGreater(first_count, 0)
        self.assertEqual(second_count, first_count)
        self.assertEqual(set(store.chunks), first_ids)
        self.assertTrue(all(
            metadata["job_id"] == "stable-adzuna-job"
            for metadata in store.chunks.values()
        ))


class FakeIngestion:
    def ingest_resume(self, candidate_id, resume):
        return 2

    def ingest_job(self, job):
        return 3


class FakeJobProvider:
    async def search_jobs(self, query=None, location=None):
        return [make_job()]


class FakeOrchestrator:
    async def analyze(self, **kwargs):
        return make_analysis()


class PersistenceEndpointTests(unittest.TestCase):
    def setUp(self):
        self.persistence = MongoPersistenceService(client=FakeMongoClient())
        self.client = TestClient(app)
        app.dependency_overrides[get_persistence_service] = lambda: self.persistence
        app.dependency_overrides[get_document_ingestion_service] = FakeIngestion
        app.dependency_overrides[get_job_provider] = FakeJobProvider
        app.dependency_overrides[get_matching_record_service] = lambda: (
            MatchingRecordService(
                candidate_lookup=lambda candidate_id: (
                    make_resume() if candidate_id == "candidate-1" else None
                ),
                job_lookup=lambda job_id: make_job() if job_id == "job-1" else None,
            )
        )
        app.dependency_overrides[get_ml_rag_orchestrator] = FakeOrchestrator

    def tearDown(self):
        app.dependency_overrides.pop(get_persistence_service, None)
        app.dependency_overrides.pop(get_document_ingestion_service, None)
        app.dependency_overrides.pop(get_job_provider, None)
        app.dependency_overrides.pop(get_matching_record_service, None)
        app.dependency_overrides.pop(get_ml_rag_orchestrator, None)
        self.client.close()

    def test_resume_upload_returns_persisted_id_and_rag_status(self):
        with (
            patch("app.routes.resume.extract_text_from_pdf", return_value="resume text"),
            patch("app.routes.resume.parse_resume", return_value=make_resume().model_dump()),
        ):
            response = self.client.post(
                "/api/resume/upload",
                files={"file": ("resume.pdf", b"%PDF-1.7 data", "application/pdf")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["candidate_id"].startswith("candidate-"))
        self.assertEqual(response.json()["rag_status"], "indexed")
        self.assertEqual(response.json()["indexed_chunks"], 2)
        stored = self.persistence._client.database["resumes"].documents[
            response.json()["candidate_id"]
        ]
        self.assertEqual(stored["extracted_text"], "resume text")
        self.assertNotIn("extracted_text", response.json())

    def test_resume_upload_accepts_pdf_when_browser_mime_type_is_generic(self):
        with (
            patch("app.routes.resume.extract_text_from_pdf", return_value="resume text"),
            patch("app.routes.resume.parse_resume", return_value=make_resume().model_dump()),
        ):
            response = self.client.post(
                "/api/resume/upload",
                files={"file": ("resume.pdf", b"%PDF-1.7 data", "application/octet-stream")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["filename"], "resume.pdf")

    def test_resume_upload_rejects_empty_extracted_text(self):
        with patch("app.routes.resume.extract_text_from_pdf", return_value="  \n"):
            response = self.client.post(
                "/api/resume/upload",
                files={"file": ("resume.pdf", b"%PDF-1.7 data", "application/pdf")},
            )
        self.assertEqual(response.status_code, 422)

    def test_job_search_save_and_list_endpoints_use_persistence(self):
        response = self.client.get("/api/jobs?query=engineer")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]["job_id"], "job-1")

        saved = self.client.post(
            "/api/jobs/job-1/save",
            json={"candidate_id": "candidate-1"},
        )

        self.assertEqual(saved.status_code, 404)

        resume_record = awaitable_result(
            self.persistence.save_resume("candidate-1", "resume.pdf", make_resume())
        )
        self.assertEqual(resume_record.candidate_id, "candidate-1")
        saved = self.client.post(
            "/api/jobs/job-1/save",
            json={"candidate_id": "candidate-1"},
        )
        listing = self.client.get("/api/jobs/saved/candidate-1")
        self.assertEqual(saved.status_code, 201)
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()[0]["job_id"], "job-1")

    def test_match_analysis_and_history_endpoints(self):
        awaitable_result(
            self.persistence.save_resume("candidate-1", "resume.pdf", make_resume())
        )
        awaitable_result(self.persistence.upsert_job(make_job()))

        response = self.client.post(
            "/api/matching/analyze",
            json={"candidate_id": "candidate-1", "job_id": "job-1"},
        )
        history = self.client.get("/api/matching/history/candidate-1")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predicted_match"], "Good Match")
        self.assertEqual(history.status_code, 200)
        self.assertEqual(history.json()[0]["analysis"]["job_id"], "job-1")

    def test_invalid_upload_and_model_inputs_are_rejected(self):
        invalid_file = self.client.post(
            "/api/resume/upload",
            files={"file": ("resume.txt", b"nope", "text/plain")},
        )
        invalid_model = self.client.post(
            "/api/matching/analyze",
            json={
                "candidate_id": "candidate-1",
                "job_id": "job-1",
                "model_name": "unsupported",
            },
        )

        self.assertEqual(invalid_file.status_code, 400)
        self.assertEqual(invalid_model.status_code, 422)


def awaitable_result(awaitable):
    import asyncio

    return asyncio.run(awaitable)


if __name__ == "__main__":
    unittest.main()
