# Step 7: RAG document preparation

## Existing source processing

- Resume PDFs are accepted by `app/routes/resume.py`, extracted by
  `app/services/resume_service.py` with PyMuPDF, then parsed into the
  `ResumeData` model. The API returns that structured result but does not save
  uploaded PDFs or parsed resumes.
- Jobs are fetched by the configured `JobProvider` through
  `app/services/job_service.py`. The Adzuna provider maps responses into the
  `Job` model. Search results are returned by the API and are not persisted.
- `app/services/text_preparation_service.py` already converts structured
  resume and job values into labeled text sections. The new preparation
  service reuses these functions and applies only final whitespace/control
  cleanup; it does not duplicate PDF extraction or job fetching.
- No real resume/job source records are currently persisted. Existing ML
  resume-job rows and embeddings are synthetic and are intentionally not copied
  into the RAG document output.

## Prepared document format

`data/rag/prepared_documents.json` is a JSON array of records with this shape:

```json
{
  "document_id": "resume-<stable opaque digest>",
  "source_type": "resume",
  "candidate_id": "<pseudonymous candidate ID>",
  "title": "Resume",
  "content": "Skills: ...\nEducation: ...\nExperience: ...",
  "metadata": {
    "skills": [],
    "education": null,
    "experience": null,
    "projects": null,
    "certifications": null
  },
  "source": {
    "source_system": "SmartApply",
    "record_origin": "structured_resume_input",
    "provenance": {}
  }
}
```

Job documents use `source_type: "job"` and `job_id`; their title is the
provided job title. The content includes available title, company, location,
description, responsibilities, required and preferred skills, experience and
education requirements, job type, and additional requirements. Job metadata
preserves structured values, while source provenance records the provider,
source record ID, and apply URL when available.

Resume content and metadata preserve professional summary, skills, education,
experience, projects, certifications, and additional information. Parsed name,
email, and phone are deliberately excluded from prepared content and metadata.
Use pseudonymous candidate IDs. Resume provenance can carry consent and
source/license references; do not place resume text, contact details, secrets,
or other unnecessary personal information in provenance.

Document IDs are deterministic hashes of the source type and record identity;
they avoid embedding candidate/job IDs in the ID itself. A resume
`source_reference` can distinguish source revisions for the same candidate.
Repeated document IDs are rejected rather than silently overwritten.

Whitespace is normalized, repeated blank lines are bounded, and common
zero-width/control formatting noise is removed. Technical terms, punctuation,
bullets, and meaningful line breaks are retained. Empty resume content, empty
job descriptions, invalid source models, and missing identifiers produce
explicit errors.

## Input and execution

The CLI consumes JSON made from existing structured API outputs; it does not
call the resume route, fetch jobs, or process PDFs. Input format:

```json
{
  "resumes": [
    {
      "candidate_id": "<pseudonymous ID>",
      "resume": {
        "professional_summary": "<structured summary>",
        "skills": ["<skill>"],
        "education": "<structured education>",
        "experience": "<structured experience>",
        "projects": ["<project>"],
        "certifications": ["<certification>"]
      },
      "provenance": {
        "source_type": "<actual source type>",
        "source_reference": "<opaque reference>",
        "consent_reference": "<opaque consent reference>"
      }
    }
  ],
  "jobs": [
    {
      "job_id": "<source job ID>",
      "title": "<job title>",
      "company": "<company>",
      "description": "<job description>",
      "source": "<authorized provider>"
    }
  ]
}
```

The omitted fields are optional according to `ResumeData` and `Job`; the job's
`job_id`, `title`, `company`, `description`, and `source` are required. The
input example uses placeholders, not source records.

From the `ai-engine` directory, run:

```powershell
python -m scripts.document_preparation.prepare_documents --input path\to\structured_sources.json
```

By default, output is written to `data/rag/prepared_documents.json`. Set
`--output path\to\prepared_documents.json` to choose another path.

The current output is `[]` because no real structured resume or job records
are persisted in the repository. No synthetic examples were copied. This step
does not chunk documents, generate embeddings, configure a vector database, or
integrate an LLM.
