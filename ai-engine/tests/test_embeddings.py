import unittest
from unittest.mock import patch

from app.models.job import Job
from app.models.resume import ResumeData
from app.services.embedding_service import (
    EmbeddingError,
    generate_embedding,
)
from app.services.text_preparation_service import (
    prepare_job_text,
    prepare_resume_text,
)


class TextPreparationTests(unittest.TestCase):
    def test_resume_text_preparation_uses_structured_fields(self):
        resume = ResumeData(
            professional_summary="Backend developer",
            skills=["Python", "FastAPI"],
            education="B.Tech Computer Science",
            experience=["Built APIs"],
            projects="Job platform",
            certifications=["Azure Fundamentals"],
            additional_information={"languages": ["English"]},
        )

        text = prepare_resume_text(resume)

        self.assertIn("Professional summary: Backend developer", text)
        self.assertIn("Skills: Python; FastAPI", text)
        self.assertIn("Certifications: Azure Fundamentals", text)
        self.assertIn("Additional information: languages: English", text)

    def test_resume_text_missing_fields_is_safe(self):
        text = prepare_resume_text(ResumeData())
        self.assertEqual(text, "")

    def test_job_text_preparation_preserves_structured_job(self):
        job = Job(
            job_id="job-1",
            title="Python Developer",
            company="Example Co",
            description="Build APIs.",
            responsibilities=["Maintain services"],
            required_skills=["Python", "FastAPI"],
            preferred_skills=["Docker"],
            experience_requirements="2 years",
            education_requirements="Bachelor degree",
            job_type="full_time",
            source="Test",
        )

        text = prepare_job_text(job)

        self.assertIn("Job title: Python Developer", text)
        self.assertIn("Company: Example Co", text)
        self.assertIn("Required skills: Python; FastAPI", text)
        self.assertIn("Preferred skills: Docker", text)
        self.assertEqual(job.title, "Python Developer")

    def test_job_missing_optional_fields_is_safe(self):
        job = Job(
            job_id="job-2",
            title="Developer",
            company="Example Co",
            description="Write code.",
            source="Test",
        )
        text = prepare_job_text(job)
        self.assertIn("Job title: Developer", text)
        self.assertNotIn("Responsibilities:", text)


class EmbeddingGenerationTests(unittest.TestCase):
    def test_empty_text_is_rejected(self):
        with self.assertRaises(EmbeddingError):
            generate_embedding("   ")

    @patch("app.services.embedding_service.get_embedding_model")
    def test_embedding_is_serializable_and_has_consistent_dimension(self, get_model):
        class Vector:
            def tolist(self):
                return [0.1, 0.2, 0.3]

        class FakeModel:
            def encode(self, text, **kwargs):
                return Vector()

        get_model.return_value = FakeModel()
        embedding = generate_embedding("Python developer")

        self.assertEqual(len(embedding), 3)
        self.assertTrue(all(isinstance(value, float) for value in embedding))

    @patch("app.services.embedding_service.get_embedding_model")
    def test_empty_model_output_is_rejected(self, get_model):
        class EmptyVector:
            def tolist(self):
                return []

        class EmptyModel:
            def encode(self, text, **kwargs):
                return EmptyVector()

        get_model.return_value = EmptyModel()
        with self.assertRaises(EmbeddingError):
            generate_embedding("text")

    def test_invalid_model_input_is_rejected(self):
        with self.assertRaises(EmbeddingError):
            generate_embedding(None)


if __name__ == "__main__":
    unittest.main()
