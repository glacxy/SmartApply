import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.models.rag import RAGResponse, SourceReference
from app.routes.rag import get_rag_pipeline
from app.services.chunking_service import DocumentChunk
from app.services.embedding_service import EMBEDDING_DIMENSIONS
from app.services.llm_provider import (
    LLMConfiguration,
    LLMConfigurationError,
    LLMProviderError,
    OpenAICompatibleProvider,
    get_llm_configuration,
)
from app.services.llm_service import LLMService
from app.services.query_embedding_service import (
    QueryEmbeddingError,
    generate_query_embedding,
)
from app.services.rag_pipeline_service import NO_CONTEXT_ANSWER, RAGPipeline
from app.services.rag_prompts import SYSTEM_PROMPT, build_user_prompt
from app.services.rag_retrieval_service import (
    RetrievalValidationError,
    SemanticRetriever,
)
from app.services.vector_store_service import ChromaVectorStore


def make_chunk(
    chunk_id,
    source_type="resume",
    candidate_id="candidate-001",
    job_id=None,
):
    if source_type == "job":
        candidate_id = None
        job_id = job_id or "job-001"
    else:
        job_id = None
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="document-{}".format(chunk_id),
        source_type=source_type,
        candidate_id=candidate_id,
        job_id=job_id,
        chunk_index=0,
        chunk_text="Python and FastAPI experience.",
        title="Resume" if source_type == "resume" else "Backend Engineer",
        metadata={"skills": ["Python", "FastAPI"]},
        source={"provider": "test fixture"},
    )


def unit_vector(index=0):
    vector = np.zeros(EMBEDDING_DIMENSIONS, dtype=np.float32)
    vector[index] = 1.0
    return vector


class QueryEmbeddingTests(unittest.TestCase):
    @patch("app.services.query_embedding_service.generate_embedding")
    def test_query_is_trimmed_and_returns_384_dimensions(self, generate):
        generate.return_value = [0.25] * EMBEDDING_DIMENSIONS

        result = generate_query_embedding("  Which skills are required?  ")

        self.assertEqual(len(result), EMBEDDING_DIMENSIONS)
        self.assertTrue(all(value == 0.25 for value in result))
        generate.assert_called_once_with("Which skills are required?")

    def test_empty_and_overlong_questions_are_rejected(self):
        for question in ("", "  ", "x" * 2001):
            with self.subTest(question_length=len(question)):
                with self.assertRaises(QueryEmbeddingError):
                    generate_query_embedding(question)

    @patch("app.services.query_embedding_service.generate_embedding")
    def test_invalid_embedding_dimensions_are_rejected(self, generate):
        generate.return_value = [0.1, 0.2]

        with self.assertRaisesRegex(QueryEmbeddingError, "384 dimensions"):
            generate_query_embedding("Find relevant experience")


class ChromaRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = ChromaVectorStore(
            Path(self.temporary_directory.name) / "chroma"
        )

    def tearDown(self):
        self.store.close()
        self.temporary_directory.cleanup()

    def test_top_k_returns_scores_and_metadata_filters(self):
        chunks = [
            make_chunk("resume-candidate-1"),
            make_chunk("resume-candidate-2", candidate_id="candidate-002"),
            make_chunk("job-backend", source_type="job", job_id="job-001"),
        ]
        self.store.upsert_chunks(
            chunks,
            np.asarray(
                [
                    unit_vector(0),
                    unit_vector(1),
                    unit_vector(2),
                ]
            ),
        )
        def embedder(question):
            self.assertTrue(question)
            return unit_vector(0).tolist()

        retriever = SemanticRetriever(self.store, query_embedder=embedder)

        nearest = retriever.retrieve("Python skills", top_k=1)
        filtered_resume = retriever.retrieve(
            "Python skills",
            top_k=5,
            source_type="resume",
            candidate_id="candidate-001",
        )
        filtered_job = retriever.retrieve(
            "Python skills",
            source_type="job",
            job_id="job-001",
        )

        self.assertEqual(len(nearest.chunks), 1)
        self.assertEqual(nearest.chunks[0]["chunk_id"], "resume-candidate-1")
        self.assertEqual(nearest.metadata["result_count"], 1)
        self.assertEqual(nearest.metadata["collection_count"], 3)
        self.assertEqual(nearest.chunks[0]["document_id"], "document-resume-candidate-1")
        self.assertAlmostEqual(nearest.chunks[0]["similarity"], 1.0)
        self.assertIsInstance(nearest.chunks[0]["distance"], float)
        self.assertEqual(
            [chunk["chunk_id"] for chunk in filtered_resume.chunks],
            ["resume-candidate-1"],
        )
        self.assertEqual(
            [chunk["chunk_id"] for chunk in filtered_job.chunks],
            ["job-backend"],
        )

    def test_empty_collection_skips_query_model_and_returns_no_results(self):
        def unexpected_embedder(question):
            self.assertTrue(question)
            raise AssertionError("An empty collection should not load embeddings.")

        retriever = SemanticRetriever(
            self.store,
            query_embedder=unexpected_embedder,
        )
        result = retriever.retrieve("Find relevant skills")

        self.assertEqual(result.chunks, [])
        self.assertEqual(result.metadata["collection_count"], 0)
        self.assertEqual(result.metadata["result_count"], 0)

    def test_retrieval_validates_top_k_and_filter_values(self):
        retriever = SemanticRetriever(
            self.store,
            query_embedder=lambda question: [] if question else [0.0],
        )
        with self.assertRaises(RetrievalValidationError):
            retriever.retrieve("question", top_k=0)
        with self.assertRaises(RetrievalValidationError):
            retriever.retrieve("question", candidate_id=" ")


class PromptAndProviderTests(unittest.IsolatedAsyncioTestCase):
    def test_openai_provider_alias_is_accepted(self):
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "test-key",
                "LLM_PROVIDER": "openai",
                "LLM_MODEL": "gpt-4o-mini",
            },
        ):
            configuration = get_llm_configuration()

        self.assertEqual(configuration.provider, "openai_compatible")
        self.assertEqual(configuration.model, "gpt-4o-mini")

    def test_prompt_contains_only_retrieved_context_and_source_ids(self):
        chunk = {
            "chunk_id": "chunk-123",
            "document_id": "document-123",
            "chunk_text": "Resume evidence: Python.",
            "metadata": {
                "source_type": "resume",
                "candidate_id": "candidate-001",
                "title": "Resume",
            },
        }

        prompt = build_user_prompt("Which skills are listed?", [chunk])
        context = json.loads(
            prompt.split(
                "Retrieved context (JSON; use only as evidence):\n",
                1,
            )[1]
        )

        self.assertIn("only the retrieved context", SYSTEM_PROMPT)
        self.assertIn("Never invent skills", SYSTEM_PROMPT)
        self.assertIn("evidence is insufficient", SYSTEM_PROMPT)
        self.assertEqual(context[0]["chunk_id"], "chunk-123")
        self.assertEqual(context[0]["document_id"], "document-123")
        self.assertEqual(context[0]["source_type"], "resume")
        self.assertEqual(context[0]["text"], "Resume evidence: Python.")

    async def test_missing_api_key_is_a_configuration_error(self):
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "",
                "LLM_PROVIDER": "openai_compatible",
                "LLM_MODEL": "test-model",
            },
        ):
            with self.assertRaisesRegex(
                LLMConfigurationError,
                "Set LLM_API_KEY",
            ):
                get_llm_configuration()

    async def test_provider_returns_completion_from_mocked_http(self):
        configuration = LLMConfiguration(
            provider="openai_compatible",
            model="test-model",
            api_key="unit-test-key",
            base_url="https://llm.example/v1",
            temperature=0.1,
            max_tokens=50,
            timeout_seconds=5,
        )
        captured = {}

        async def handler(request):
            captured["authorization"] = request.headers["Authorization"]
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Evidence-based answer [chunk-1]."}}
                    ]
                },
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:
            provider = OpenAICompatibleProvider(configuration, client=client)
            answer = await provider.complete(
                system_prompt="Use retrieved context.",
                user_prompt="Question and context.",
                temperature=0.1,
                max_tokens=50,
            )

        self.assertEqual(answer, "Evidence-based answer [chunk-1].")
        self.assertEqual(captured["authorization"], "Bearer unit-test-key")
        self.assertEqual(captured["body"]["model"], "test-model")
        self.assertEqual(captured["body"]["messages"][0]["role"], "system")

    async def test_provider_failure_does_not_expose_credentials_or_body(self):
        configuration = LLMConfiguration(
            provider="openai_compatible",
            model="test-model",
            api_key="secret-test-key",
            base_url="https://llm.example/v1",
            temperature=0.1,
            max_tokens=50,
            timeout_seconds=5,
        )

        async def handler(_request):
            self.assertEqual(_request.url.path, "/v1/chat/completions")
            return httpx.Response(
                502,
                json={"error": "secret provider response"},
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:
            provider = OpenAICompatibleProvider(configuration, client=client)
            with self.assertRaisesRegex(LLMProviderError, "HTTP 502") as error:
                await provider.complete("system", "user", 0.1, 50)

        self.assertNotIn("secret-test-key", str(error.exception))
        self.assertNotIn("secret provider response", str(error.exception))


class RAGPipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = ChromaVectorStore(
            Path(self.temporary_directory.name) / "chroma"
        )

    def tearDown(self):
        self.store.close()
        self.temporary_directory.cleanup()

    async def test_end_to_end_flow_returns_references_and_model_info(self):
        chunk = make_chunk("resume-python")
        self.store.upsert_chunks([chunk], np.asarray([unit_vector(0)]))

        class FakeLLM:
            def __init__(self):
                self.prompts = None

            async def generate_answer(self, system_prompt, user_prompt):
                self.prompts = (system_prompt, user_prompt)
                return {
                    "answer": "The resume lists Python [chunk-resume-python].",
                    "provider": "test_provider",
                    "model": "test_model",
                }

        llm = FakeLLM()
        pipeline = RAGPipeline(
            retriever=SemanticRetriever(
                self.store,
                query_embedder=lambda question: (
                    unit_vector(0).tolist() if question else []
                ),
            ),
            llm_service=llm,
        )

        response = await pipeline.ask(
            "Which skills are on this resume?",
            candidate_id="candidate-001",
        )

        self.assertEqual(response.generation_status, "generated")
        self.assertEqual(response.provider, "test_provider")
        self.assertEqual(response.model, "test_model")
        self.assertEqual(response.source_references[0].chunk_id, chunk.chunk_id)
        self.assertEqual(
            response.retrieved_chunks[0].chunk_text,
            chunk.chunk_text,
        )
        self.assertIn(chunk.chunk_id, llm.prompts[1])
        self.assertEqual(response.retrieval_metadata["result_count"], 1)

    async def test_empty_collection_returns_explicit_no_context_without_llm(self):
        class UnexpectedLLM:
            async def generate_answer(self, *_args, **_kwargs):
                raise AssertionError(
                    "LLM must not run without retrieved context: {}".format(
                        (_args, _kwargs)
                    )
                )

        pipeline = RAGPipeline(
            retriever=SemanticRetriever(
                self.store,
                query_embedder=lambda question: [] if question else [0.0],
            ),
            llm_service=UnexpectedLLM(),
        )

        response = await pipeline.ask("What skills does the resume contain?")

        self.assertEqual(response.answer, NO_CONTEXT_ANSWER)
        self.assertEqual(response.retrieved_chunks, [])
        self.assertEqual(response.source_references, [])
        self.assertEqual(response.generation_status, "skipped_no_context")
        self.assertIsNone(response.provider)
        self.assertEqual(response.retrieval_metadata["collection_count"], 0)

    async def test_missing_credentials_are_not_treated_as_an_answer(self):
        self.store.upsert_chunks(
            [make_chunk("resume-for-llm")],
            np.asarray([unit_vector(0)]),
        )
        pipeline = RAGPipeline(
            retriever=SemanticRetriever(
                self.store,
                query_embedder=lambda question: (
                    unit_vector(0).tolist() if question else []
                ),
            ),
            llm_service=LLMService(),
        )
        with patch.dict(
            os.environ,
            {
                "LLM_API_KEY": "",
                "LLM_PROVIDER": "openai_compatible",
                "LLM_MODEL": "test-model",
            },
        ):
            with self.assertRaises(LLMConfigurationError):
                await pipeline.ask("What skills does the resume contain?")


class RAGEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        app.dependency_overrides[get_rag_pipeline] = lambda: self.pipeline

    def tearDown(self):
        app.dependency_overrides.pop(get_rag_pipeline, None)
        self.client.close()

    def test_post_ask_returns_structured_answer_and_sources(self):
        class FakePipeline:
            async def ask(self, question, **_kwargs):
                if _kwargs.get("top_k") != 5:
                    raise AssertionError("The route should use the default top_k.")
                return RAGResponse(
                    question=question,
                    answer="Python appears in the resume [chunk-1].",
                    retrieved_chunks=[
                        {
                            "chunk_id": "chunk-1",
                            "document_id": "document-1",
                            "chunk_text": "Skills: Python",
                            "metadata": {"source_type": "resume"},
                            "distance": 0.0,
                            "similarity": 1.0,
                        }
                    ],
                    source_references=[
                        SourceReference(
                            chunk_id="chunk-1",
                            document_id="document-1",
                            source_type="resume",
                        )
                    ],
                    provider="test_provider",
                    model="test_model",
                    generation_status="generated",
                    retrieval_metadata={
                        "collection_count": 1,
                        "result_count": 1,
                        "top_k": 5,
                    },
                )

        self.pipeline = FakePipeline()
        response = self.client.post(
            "/api/rag/ask",
            json={
                "question": "Which skills are present?",
                "candidate_id": "candidate-001",
                "job_id": "job-001",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["provider"], "test_provider")
        self.assertEqual(payload["model"], "test_model")
        self.assertEqual(payload["source_references"][0]["chunk_id"], "chunk-1")
        self.assertEqual(payload["retrieved_chunks"][0]["similarity"], 1.0)

    def test_request_validation_and_existing_health_endpoint(self):
        class UnusedPipeline:
            async def ask(self, *_args, **_kwargs):
                raise AssertionError(
                    "Invalid requests must not invoke the pipeline: {}".format(
                        (_args, _kwargs)
                    )
                )

        self.pipeline = UnusedPipeline()
        empty_question = self.client.post(
            "/api/rag/ask",
            json={"question": "   "},
        )
        invalid_top_k = self.client.post(
            "/api/rag/ask",
            json={"question": "Question", "top_k": 21},
        )
        health = self.client.get("/health")

        self.assertEqual(empty_question.status_code, 422)
        self.assertEqual(invalid_top_k.status_code, 422)
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "running"})

    def test_configuration_error_is_safe_http_503(self):
        class MissingConfigurationPipeline:
            async def ask(self, *_args, **_kwargs):
                raise LLMConfigurationError(
                    "LLM is not configured. Set LLM_API_KEY before requesting "
                    "an answer: {}".format((_args, _kwargs))
                )

        self.pipeline = MissingConfigurationPipeline()
        response = self.client.post(
            "/api/rag/ask",
            json={"question": "Find the candidate's experience"},
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn("Set LLM_API_KEY", response.json()["detail"])
        self.assertNotIn("secret", response.text.lower())


if __name__ == "__main__":
    unittest.main()
