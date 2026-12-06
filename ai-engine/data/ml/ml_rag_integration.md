# Step 11: ML + RAG job-match analysis

SmartApply combines its existing trained job-matching pipelines with the Step 10
retrieval-augmented generation (RAG) components. The ML result provides a
consistent model prediction; retrieved document chunks provide traceable
evidence for a separate, personalized explanation.

## Architecture

```text
Candidate ID + Job ID
        |
        v
Configured structured-record lookup (ResumeData + Job)
        |
        +------------------------------+
        |                              |
        v                              v
Shared feature engineering       Filtered ChromaDB retrieval
        |                        (resume by candidate_id,
        v                         job by job_id and source_type)
Existing ML pipeline                    |
(Random Forest by default)              v
        |                         Evidence + source references
        |                              |
        +---------------+--------------+
                        v
                Context construction
                        |
                        v
                Existing LLM provider
                        |
                        v
         Structured ML + RAG match analysis
```

## Prediction and explanation are separate

`MLMatchingService` loads the existing serialized Logistic Regression or Random
Forest pipeline. It does not train, rewrite, or otherwise modify model
artifacts. Random Forest is the default; `logistic_regression` can be selected
per request.

The service uses the existing feature engineering helpers and preserves this
model input order:

1. `semantic_similarity`
2. `skills_overlap`
3. `required_skills_coverage`
4. `experience_difference`
5. `experience_available`
6. `education_match`
7. `education_available`

Resume/job text and embeddings reuse the existing text-preparation and
embedding services. Numeric experience is only supplied when it is explicitly
represented as a number or an unambiguous years value; otherwise the existing
feature builder marks experience unavailable. Match probability is the
pipeline's probability for the `Good Match` class, not a calibrated hiring
probability.

The RAG explanation is generated only after the ML prediction and is returned
in a separate `explanation` field. The model category and probability are
never parsed from or replaced by LLM output. The prompt constrains the
explanation to retrieved evidence, asks it to cite chunk IDs, and requires it to
call out incomplete evidence.

## Evidence retrieval and context

Resume chunks are retrieved with `source_type=resume` and the requested
`candidate_id`; job-description chunks use `source_type=job` and the requested
`job_id`. These filters are applied separately because Step 10 stores only the
source-specific identifier on each chunk. The orchestration layer also checks
returned metadata before accepting a chunk. Evidence retains its document ID,
chunk ID, source type, text, and similarity. Source references are made only
from those accepted chunks.

An empty collection or missing matching document returns empty evidence and
does not call the LLM. Skills are reported as supported or not found only when
resume evidence was retrieved. If there is no resume evidence, both skill lists
remain empty rather than treating an empty search as proof that a skill is
missing. A skill is reported as missing only when resume evidence exists and it
is also absent from a populated structured skills list; empty or incomplete
resume data does not establish that a skill is missing. Retrieved evidence can
still be incomplete, so an unmentioned skill is not proof that the candidate
lacks it.

## Record lookup limitation

The current application has no repository that resolves candidate IDs to
structured `ResumeData` records or job IDs to persisted `Job` records. Resume
upload returns parsed data but does not persist it, and job search returns
provider results without a local record lookup. Consequently, the new endpoint
uses an injectable `MatchingRecordService` boundary. The default configuration
returns HTTP 503 with a clear lookup-not-configured message; a configured
repository can be supplied through that boundary. A configured lookup that
does not find the requested record returns HTTP 404. No synthetic or fabricated
production records are created.

## API

```http
POST /api/matching/analyze
Content-Type: application/json
```

```json
{
  "candidate_id": "candidate-001",
  "job_id": "job-001",
  "model_name": "random_forest"
}
```

`model_name` may be `random_forest` or `logistic_regression`; it defaults to
`random_forest`. The response contains the selected model, predicted category,
Good Match probability, the experimental warning, ordered engineered features,
separate resume/job evidence, evidence-supported and not-found required skills,
explanation generation status, and source references.

Example response (prediction values and evidence are illustrative response
shape only; no candidate or job records are included in this repository):

```json
{
  "candidate_id": "candidate-001",
  "job_id": "job-001",
  "selected_model": "random_forest",
  "predicted_match": "Good Match",
  "match_probability": 0.72,
  "experimental_prediction_warning": "Experimental only: this model was trained on 8 synthetic records with a 2-record test set. Its probabilities are unvalidated model scores, not real-world hiring probabilities.",
  "engineered_features": {
    "semantic_similarity": 0.81,
    "skills_overlap": 0.5,
    "required_skills_coverage": 0.67,
    "experience_difference": 1.0,
    "experience_available": 1.0,
    "education_match": 1.0,
    "education_available": 1.0
  },
  "resume_evidence": [],
  "job_evidence": [],
  "matched_skills": [],
  "missing_required_skills": [],
  "explanation": "Evidence is insufficient: no relevant resume or job-description chunks were retrieved. The ML prediction is still available, but no evidence-based skills, experience, or education explanation can be provided.",
  "explanation_generation_status": "insufficient_evidence",
  "source_references": [],
  "retrieval_metadata": {
    "resume": {
      "collection_name": "smartapply_documents",
      "collection_count": 0,
      "result_count": 0,
      "top_k": 5,
      "filters": {
        "candidate_id": "candidate-001",
        "source_type": "resume"
      },
      "distance_metric": "cosine"
    },
    "job": {
      "collection_name": "smartapply_documents",
      "collection_count": 0,
      "result_count": 0,
      "top_k": 5,
      "filters": {
        "job_id": "job-001",
        "source_type": "job"
      },
      "distance_metric": "cosine"
    }
  }
}
```

If evidence exists but LLM credentials are missing, the endpoint still returns
the ML prediction and evidence, sets `explanation_generation_status` to
`unavailable`, and explains that generation was unavailable. Provider failures
use status `failed` without discarding the prediction.

## Experimental limitations

The current training dataset contains only 8 synthetic records; evaluation
used a 2-record test set. Neither model's predictions or class probabilities
are validated real-world hiring probabilities, and they must not be presented
as evidence of real-world accuracy. The warning is included with every result.
RAG evidence is limited to documents already ingested into the Step 10
collection and may be absent or incomplete.

## Run and test

From `ai-engine`:

```powershell
python -m unittest tests.test_ml_rag_integration
python -m unittest discover -s tests
```

The tests use saved local model artifacts, fake embedding/retrieval/LLM
dependencies, and FastAPI dependency overrides. They do not retrain models or
make paid LLM requests.