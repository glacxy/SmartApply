import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.models.job import Job
from app.models.matching import MatchAnalysisResponse, MatchEvidence
from app.models.resume import ResumeData
from app.routes.matching import (
    get_matching_record_service,
    get_ml_rag_orchestrator,
)
from app.services.mongo_persistence_service import PersistenceConfigurationError
from app.services.runtime_resources import get_persistence_service
from app.services.llm_provider import LLMConfigurationError, LLMProviderError
from app.services.matching_records_service import MatchingRecordService
from app.services.ml_matching_service import (
    DEFAULT_MODEL_PATHS,
    EXPERIMENTAL_PREDICTION_WARNING,
    MLMatchPrediction,
    MLMatchingService,
    ModelArtifactError,
)
from app.services.ml_rag_orchestration_service import (
    MLRAGOrchestrationService,
    build_explanation_context,
)
from app.services.rag_retrieval_service import RetrievalResult
from scripts.feature_engineering.utils import FEATURE_COLUMNS


CANDIDATE_ID = "candidate-test"
JOB_ID = "job-test"


def make_resume() -> ResumeData:
    return ResumeData(
        professional_summary="Backend engineer with five years of experience.",
        skills=["Python", "FastAPI"],
        education="Bachelor's degree in Computer Science",
        experience="5 years",
    )


def make_job() -> Job:
    return Job(
        job_id=JOB_ID,
        title="Backend Engineer",
        company="Example Co",
        description="Build Python services and maintain APIs.",
        required_skills=["Python", "Kubernetes"],
        experience_requirements="4+ years",
        education_requirements="Bachelor's degree",
        source="test-provider",
    )


def make_chunk(
    chunk_id: str,
    source_type: str,
    source_id: str,
    text: str,
) -> dict:
    metadata = {
        "source_type": source_type,
        "title": "Resume" if source_type == "resume" else "Backend Engineer",
    }
    metadata["candidate_id" if source_type == "resume" else "job_id"] = source_id
    return {
        "chunk_id": chunk_id,
        "document_id": "document-{}".format(chunk_id),
        "chunk_text": text,
        "metadata": metadata,
        "distance": 0.1,
        "similarity": 0.9,
    }


class MLMatchingServiceTests(unittest.TestCase):
    def setUp(self):
        self.embedder_calls = []

        def fake_embedder(text):
            self.embedder_calls.append(text)
            return np.ones(384, dtype=np.float64)

        self.service = MLMatchingService(embedder=fake_embedder)

    def test_existing_model_artifacts_load_and_predict_in_order(self):
        for model_name in ("logistic_regression", "random_forest"):
            with self.subTest(model=model_name):
                result = self.service.predict(
                    CANDIDATE_ID,
                    make_resume(),
                    make_job(),
                    model_name=model_name,
                )

                self.assertEqual(result.selected_model, model_name)
                self.assertIn(result.predicted_match, {"Good Match", "Poor Match"})
                self.assertGreaterEqual(result.match_probability, 0.0)
                self.assertLessEqual(result.match_probability, 1.0)
                self.assertEqual(tuple(result.engineered_features), FEATURE_COLUMNS)
                self.assertEqual(
                    set(result.class_probabilities),
                    {"Good Match", "Poor Match"},
                )
                self.assertAlmostEqual(
                    sum(result.class_probabilities.values()),
                    1.0,
                )
        self.assertEqual(len(self.embedder_calls), 4)

    def test_model_artifacts_exist_without_retraining(self):
        self.assertTrue(DEFAULT_MODEL_PATHS["logistic_regression"].is_file())
        self.assertTrue(DEFAULT_MODEL_PATHS["random_forest"].is_file())

    def test_missing_model_artifact_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.joblib"
            service = MLMatchingService(
                model_paths={
                    "logistic_regression": missing,
                    "random_forest": missing,
                },
                embedder=lambda text: np.full(384, len(text), dtype=np.float64),
            )
            with self.assertRaises(ModelArtifactError):
                service.predict(
                    CANDIDATE_ID,
                    make_resume(),
                    make_job(),
                    model_name="random_forest",
                )

    def test_invalid_model_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "model_name"):
            self.service.predict(
                CANDIDATE_ID,
                make_resume(),
                make_job(),
                model_name="unsupported",
            )

    def test_experience_is_only_used_when_unambiguous(self):
        resume = make_resume().model_copy(update={"experience": "2019 - present"})
        result = self.service.predict(CANDIDATE_ID, resume, make_job())

        self.assertEqual(result.engineered_features["experience_available"], 0.0)


class FakeMLMatchingService:
    def __init__(self):
        self.calls = []
        self.prediction = MLMatchPrediction(
            selected_model="random_forest",
            predicted_match="Good Match",
            match_probability=0.75,
            class_probabilities={"Poor Match": 0.25, "Good Match": 0.75},
            engineered_features={
                name: float(index)
                for index, name in enumerate(FEATURE_COLUMNS)
            },
        )

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return self.prediction


class FakeRetriever:
    def __init__(self, resume_chunks=None, job_chunks=None):
        self.resume_chunks = resume_chunks or []
        self.job_chunks = job_chunks or []
        self.calls = []

    def retrieve(self, **kwargs):
        self.calls.append(kwargs)
        source_type = kwargs["source_type"]
        chunks = (
            self.resume_chunks if source_type == "resume" else self.job_chunks
        )
        return RetrievalResult(
            chunks=chunks,
            metadata={
                "filters": {
                    "source_type": source_type,
                    "candidate_id": kwargs.get("candidate_id"),
                    "job_id": kwargs.get("job_id"),
                },
                "result_count": len(chunks),
            },
        )


class FakeLLM:
    def __init__(self, answer="Supported explanation [resume-chunk].", error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    async def generate_answer(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        return {
            "answer": self.answer,
            "provider": "mock",
            "model": "mock-model",
        }


class MLRAGOrchestrationTests(unittest.IsolatedAsyncioTestCase):
    def make_service(self, resume_chunks=None, job_chunks=None, llm=None):
        self.ml = FakeMLMatchingService()
        self.retriever = FakeRetriever(resume_chunks, job_chunks)
        self.llm = llm or FakeLLM()
        return MLRAGOrchestrationService(
            ml_matching_service=self.ml,
            retriever=self.retriever,
            llm_service=self.llm,
        )

    async def test_retrieval_filters_skills_and_source_references(self):
        resume_chunks = [
            make_chunk(
                "resume-chunk",
                "resume",
                CANDIDATE_ID,
                "Skills include Python and FastAPI.",
            ),
            make_chunk(
                "other-candidate",
                "resume",
                "another-candidate",
                "Kubernetes experience.",
            ),
        ]
        job_chunks = [
            make_chunk(
                "job-chunk",
                "job",
                JOB_ID,
                "Python and Kubernetes are required.",
            ),
            make_chunk(
                "other-job",
                "job",
                "another-job",
                "Unrelated posting.",
            ),
        ]
        service = self.make_service(resume_chunks, job_chunks)

        result = await service.analyze(
            CANDIDATE_ID,
            JOB_ID,
            make_resume(),
            make_job(),
        )

        self.assertEqual(self.retriever.calls[0]["source_type"], "resume")
        self.assertEqual(self.retriever.calls[0]["candidate_id"], CANDIDATE_ID)
        self.assertNotIn("job_id", self.retriever.calls[0])
        self.assertEqual(self.retriever.calls[1]["source_type"], "job")
        self.assertEqual(self.retriever.calls[1]["job_id"], JOB_ID)
        self.assertNotIn("candidate_id", self.retriever.calls[1])
        self.assertEqual(
            [item.chunk_id for item in result.resume_evidence],
            ["resume-chunk"],
        )
        self.assertEqual(
            [item.chunk_id for item in result.job_evidence],
            ["job-chunk"],
        )
        self.assertEqual(result.matched_skills, ["Python"])
        self.assertEqual(result.missing_required_skills, ["Kubernetes"])
        self.assertEqual(
            [reference.chunk_id for reference in result.source_references],
            ["resume-chunk", "job-chunk"],
        )
        self.assertEqual(result.source_references[0].candidate_id, CANDIDATE_ID)
        self.assertEqual(result.source_references[1].job_id, JOB_ID)
        self.assertEqual(result.explanation_generation_status, "generated")
        self.assertIn("resume-chunk", self.llm.calls[0][1])
        self.assertEqual(result.predicted_match, "Good Match")
        self.assertEqual(result.match_probability, 0.75)

    async def test_empty_evidence_skips_llm_and_does_not_call_skills_missing(self):
        service = self.make_service()

        result = await service.analyze(
            CANDIDATE_ID,
            JOB_ID,
            make_resume(),
            make_job(),
        )

        self.assertEqual(
            result.explanation_generation_status,
            "insufficient_evidence",
        )
        self.assertIn("Evidence is insufficient", result.explanation)
        self.assertEqual(result.resume_evidence, [])
        self.assertEqual(result.job_evidence, [])
        self.assertEqual(result.matched_skills, [])
        self.assertEqual(result.missing_required_skills, [])
        self.assertEqual(result.source_references, [])
        self.assertEqual(self.llm.calls, [])
        self.assertEqual(result.predicted_match, "Good Match")

    async def test_job_only_evidence_does_not_infer_resume_skill_absence(self):
        job = make_chunk(
            "job-chunk",
            "job",
            JOB_ID,
            "Python and Kubernetes are required.",
        )
        service = self.make_service(job_chunks=[job])

        result = await service.analyze(
            CANDIDATE_ID,
            JOB_ID,
            make_resume(),
            make_job(),
        )

        self.assertEqual(result.resume_evidence, [])
        self.assertEqual(len(result.job_evidence), 1)
        self.assertEqual(result.matched_skills, [])
        self.assertEqual(result.missing_required_skills, [])
        self.assertEqual(result.explanation_generation_status, "generated")
        self.assertIn("resume evidence is unavailable", self.llm.calls[0][1])

    async def test_incomplete_resume_evidence_does_not_claim_missing_skills(self):
        resume = make_chunk(
            "resume-chunk",
            "resume",
            CANDIDATE_ID,
            "Python",
        )
        service = self.make_service(resume_chunks=[resume])
        partial_resume = make_resume().model_copy(update={"skills": []})

        result = await service.analyze(
            CANDIDATE_ID,
            JOB_ID,
            partial_resume,
            make_job(),
        )

        self.assertEqual(result.matched_skills, ["Python"])
        self.assertEqual(result.missing_required_skills, [])

    async def test_llm_missing_credentials_preserves_prediction_and_evidence(self):
        resume = make_chunk(
            "resume-chunk",
            "resume",
            CANDIDATE_ID,
            "Python",
        )
        service = self.make_service(
            resume_chunks=[resume],
            llm=FakeLLM(error=LLMConfigurationError("credentials missing")),
        )

        result = await service.analyze(
            CANDIDATE_ID,
            JOB_ID,
            make_resume(),
            make_job(),
        )

        self.assertEqual(result.explanation_generation_status, "unavailable")
        self.assertEqual(result.predicted_match, "Good Match")
        self.assertEqual(result.match_probability, 0.75)
        self.assertEqual(len(result.resume_evidence), 1)

    async def test_llm_provider_failure_preserves_prediction_and_evidence(self):
        resume = make_chunk(
            "resume-chunk",
            "resume",
            CANDIDATE_ID,
            "Python",
        )
        service = self.make_service(
            resume_chunks=[resume],
            llm=FakeLLM(error=LLMProviderError("provider unavailable")),
        )

        result = await service.analyze(
            CANDIDATE_ID,
            JOB_ID,
            make_resume(),
            make_job(),
        )

        self.assertEqual(result.explanation_generation_status, "failed")
        self.assertEqual(result.predicted_match, "Good Match")
        self.assertEqual(result.match_probability, 0.75)
        self.assertIn("failed", result.explanation)

    async def test_context_contains_features_and_source_evidence(self):
        evidence = MatchEvidence(
            chunk_id="chunk-context",
            document_id="document-context",
            source_type="resume",
            text="Python experience",
            similarity=0.9,
        )
        context = build_explanation_context(
            candidate_id=CANDIDATE_ID,
            job_id=JOB_ID,
            predicted_match="Poor Match",
            match_probability=0.2,
            engineered_features={"skills_overlap": 0.5},
            resume_evidence=[evidence],
            job_evidence=[],
            matched_skills=["Python"],
            missing_required_skills=[],
            required_skills=["Python"],
        )

        self.assertEqual(context["ml_prediction"]["category"], "Poor Match")
        self.assertEqual(context["resume_evidence"][0]["chunk_id"], "chunk-context")
        self.assertIn(
            "job-description evidence is unavailable",
            context["limitations"],
        )
        self.assertEqual(context["engineered_features"]["skills_overlap"], 0.5)

    async def test_prediction_warning_is_explicit(self):
        result = await self.make_service().analyze(
            CANDIDATE_ID,
            JOB_ID,
            make_resume(),
            make_job(),
        )

        self.assertEqual(
            result.experimental_prediction_warning,
            EXPERIMENTAL_PREDICTION_WARNING,
        )
        self.assertIn("8 synthetic records", result.experimental_prediction_warning)
        self.assertIn(
            "not real-world hiring probabilities",
            result.experimental_prediction_warning,
        )


class MatchingEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        class FakePersistence:
            async def save_analysis(inner_self, analysis):
                return None

            async def find_resume_data(inner_self, candidate_id):
                raise PersistenceConfigurationError(
                    "MongoDB persistence is not configured. Set MONGODB_URI."
                )

            async def find_job_data(inner_self, job_id):
                raise PersistenceConfigurationError(
                    "MongoDB persistence is not configured. Set MONGODB_URI."
                )

        app.dependency_overrides[get_persistence_service] = lambda: FakePersistence()
        app.dependency_overrides[get_matching_record_service] = lambda: (
            MatchingRecordService(
                candidate_lookup=lambda candidate_id: (
                    make_resume() if candidate_id == CANDIDATE_ID else None
                ),
                job_lookup=lambda job_id: make_job() if job_id == JOB_ID else None,
            )
        )
        app.dependency_overrides[get_ml_rag_orchestrator] = lambda: (
            self.make_orchestrator()
        )

    def tearDown(self):
        app.dependency_overrides.pop(get_matching_record_service, None)
        app.dependency_overrides.pop(get_ml_rag_orchestrator, None)
        app.dependency_overrides.pop(get_persistence_service, None)
        self.client.close()

    @staticmethod
    def make_response(model_name="random_forest"):
        return MatchAnalysisResponse(
            candidate_id=CANDIDATE_ID,
            job_id=JOB_ID,
            selected_model=model_name,
            predicted_match="Good Match",
            match_probability=0.75,
            experimental_prediction_warning=EXPERIMENTAL_PREDICTION_WARNING,
            engineered_features={name: 0.0 for name in FEATURE_COLUMNS},
            resume_evidence=[],
            job_evidence=[],
            matched_skills=[],
            missing_required_skills=[],
            explanation="Evidence is insufficient.",
            explanation_generation_status="insufficient_evidence",
            source_references=[],
            retrieval_metadata={},
        )

    def make_orchestrator(self):
        class FakeOrchestrator:
            async def analyze(inner_self, **kwargs):
                return MatchingEndpointTests.make_response(kwargs["model_name"])

        return FakeOrchestrator()

    def test_endpoint_returns_structured_analysis(self):
        response = self.client.post(
            "/api/matching/analyze",
            json={
                "candidate_id": CANDIDATE_ID,
                "job_id": JOB_ID,
                "model_name": "random_forest",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["selected_model"], "random_forest")
        self.assertEqual(payload["predicted_match"], "Good Match")
        self.assertEqual(payload["match_probability"], 0.75)
        self.assertIn(
            "experimental",
            payload["experimental_prediction_warning"].lower(),
        )

    def test_endpoint_validates_model_and_reports_missing_records(self):
        invalid_model = self.client.post(
            "/api/matching/analyze",
            json={
                "candidate_id": CANDIDATE_ID,
                "job_id": JOB_ID,
                "model_name": "svm",
            },
        )
        missing_record = self.client.post(
            "/api/matching/analyze",
            json={
                "candidate_id": "missing-candidate",
                "job_id": JOB_ID,
            },
        )

        self.assertEqual(invalid_model.status_code, 422)
        self.assertEqual(missing_record.status_code, 404)

    def test_endpoint_reports_unconfigured_record_lookup(self):
        app.dependency_overrides.pop(get_matching_record_service, None)
        response = self.client.post(
            "/api/matching/analyze",
            json={
                "candidate_id": CANDIDATE_ID,
                "job_id": JOB_ID,
            },
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn("persistence", response.json()["detail"].lower())


if __name__ == "__main__":
    unittest.main()