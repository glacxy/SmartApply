import json
import tempfile
import unittest
from pathlib import Path

from app.services.document_preparation_service import (
    DocumentPreparationError,
    clean_document_text,
    prepare_documents,
    prepare_job_document,
    prepare_resume_document,
    write_prepared_documents,
)


class DocumentPreparationTests(unittest.TestCase):
    def setUp(self):
        self.resume = {
            "professional_summary": "Backend engineer",
            "skills": ["Python", "C++", "FastAPI"],
            "education": "BSc Computer Science",
            "experience": "Built APIs",
            "projects": ["Search service"],
            "certifications": ["Cloud fundamentals"],
        }
        self.job = {
            "job_id": "job-fixture-1",
            "title": "Backend Engineer",
            "company": "Example Company",
            "location": "Remote",
            "description": "Build and maintain backend APIs.",
            "responsibilities": ["Design services", "Review code"],
            "required_skills": ["Python", "FastAPI"],
            "preferred_skills": ["Docker"],
            "experience_requirements": "3 years",
            "education_requirements": "Relevant degree or equivalent experience",
            "job_type": "Full-time",
            "additional_requirements": {"work_authorization": "Required"},
            "apply_url": "https://example.invalid/jobs/fixture-1",
            "source": "Fixture",
            "posted_date": "2026-01-02T03:04:05Z",
        }

    def test_resume_document_preserves_relevant_sections_and_metadata(self):
        document = prepare_resume_document(
            "candidate-fixture-1",
            self.resume,
            provenance={
                "source_type": "resume_pdf_upload",
                "source_reference": "opaque-upload-ref-1",
                "consent_reference": "opaque-consent-ref-1",
            },
        )

        self.assertEqual(document.source_type, "resume")
        self.assertEqual(document.candidate_id, "candidate-fixture-1")
        self.assertIsNone(document.job_id)
        self.assertIn("Skills: Python; C++; FastAPI", document.content)
        self.assertIn("Education: BSc Computer Science", document.content)
        self.assertIn("Projects: Search service", document.content)
        self.assertIn("Certifications: Cloud fundamentals", document.content)
        self.assertEqual(document.metadata["skills"], self.resume["skills"])
        self.assertEqual(
            document.source["provenance"]["consent_reference"],
            "opaque-consent-ref-1",
        )
        self.assertNotIn("email", document.metadata)
        self.assertNotIn("phone", document.metadata)

    def test_job_document_preserves_job_content_and_provenance(self):
        document = prepare_job_document(self.job)

        self.assertEqual(document.source_type, "job")
        self.assertEqual(document.job_id, "job-fixture-1")
        self.assertIsNone(document.candidate_id)
        self.assertIn("Job title: Backend Engineer", document.content)
        self.assertIn("Company: Example Company", document.content)
        self.assertIn("Responsibilities: Design services; Review code", document.content)
        self.assertEqual(
            document.metadata["required_skills"],
            ["Python", "FastAPI"],
        )
        self.assertEqual(document.source["provider"], "Fixture")
        self.assertEqual(
            document.source["source_url"],
            "https://example.invalid/jobs/fixture-1",
        )

    def test_clean_text_removes_format_noise_and_preserves_technical_terms(self):
        cleaned = clean_document_text(
            "  Python\tC++\u200b\r\n\r\n\r\nFastAPI\x0c  "
        )

        self.assertEqual(cleaned, "Python C++\n\nFastAPI")

    def test_empty_resume_and_empty_job_description_are_rejected(self):
        with self.assertRaisesRegex(DocumentPreparationError, "no usable"):
            prepare_resume_document("candidate-fixture-empty", {})

        empty_description = dict(self.job)
        empty_description["description"] = " \n "
        with self.assertRaisesRegex(DocumentPreparationError, "no usable description"):
            prepare_job_document(empty_description)

        empty_company = dict(self.job)
        empty_company["company"] = " "
        with self.assertRaisesRegex(DocumentPreparationError, "no usable company"):
            prepare_job_document(empty_company)

    def test_document_ids_are_deterministic_unique_and_duplicate_ids_rejected(self):
        first = prepare_resume_document("candidate-fixture-1", self.resume)
        same = prepare_resume_document("candidate-fixture-1", self.resume)
        different = prepare_resume_document("candidate-fixture-2", self.resume)

        self.assertEqual(first.document_id, same.document_id)
        self.assertNotEqual(first.document_id, different.document_id)
        self.assertNotEqual(first.document_id, prepare_job_document(self.job).document_id)
        with self.assertRaisesRegex(DocumentPreparationError, "Duplicate document_id"):
            prepare_documents(
                resumes=[
                    {"candidate_id": "candidate-fixture-1", "resume": self.resume},
                    {"candidate_id": "candidate-fixture-1", "resume": self.resume},
                ]
            )

    def test_output_is_json_and_empty_collection_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "prepared_documents.json"
            write_prepared_documents([], output)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), [])

            documents = prepare_documents(
                resumes=[
                    {
                        "candidate_id": "candidate-fixture-1",
                        "resume": self.resume,
                    }
                ],
                jobs=[self.job],
            )
            write_prepared_documents(documents, output)
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(len(payload), 2)
        self.assertEqual(payload[0]["source_type"], "resume")
        self.assertEqual(payload[1]["source_type"], "job")


if __name__ == "__main__":
    unittest.main()
