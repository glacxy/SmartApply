# SmartApply Step 12: Persistence and Frontend

This step connects the existing resume, job-search, RAG, and ML+RAG services to
MongoDB and a React career-assistant chat. It does not create example
candidate/job records or alter the trained models.

## Architecture

```text
React career-assistant chat
   |  typed HTTP client (VITE_API_BASE_URL)
   v
FastAPI routes
   |-- Resume upload --> PDF extraction --> structured resume --> MongoDB
   |                                             |
   |                                             v
   |                                      Step 10 preparation/chunking/
   |                                      embeddings --> ChromaDB
   |
   |-- Job search --> Adzuna --> MongoDB --> Step 10 ingestion --> ChromaDB
   |
   |-- Save job / history ---------------------> MongoDB
   |
   `-- Match analysis --> MongoDB records --> Step 11 ML prediction
                                              + filtered RAG evidence
                                              + optional LLM explanation
                                              --> persisted analysis history
```

MongoDB is accessed through `MongoPersistenceService`, which uses PyMongo's
async client and creates the required indexes. Route dependencies and the
document ingestor are injectable for tests. MongoDB is never replaced with an
in-memory store: missing configuration and connectivity failures are explicit
service-unavailable responses.

## Configuration and startup

Copy `ai-engine/app/.env.example` to `ai-engine/app/.env` and set values for
your environment:

```dotenv
MONGODB_URI=mongodb://localhost:27017
MONGODB_DATABASE=smartapply
ADZUNA_APP_ID=
ADZUNA_APP_KEY=
ADZUNA_COUNTRY=gb
SMARTAPPLY_CORS_ORIGINS=http://localhost:5173
LLM_PROVIDER=openai_compatible
LLM_API_KEY=
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
```

Keep credentials out of source control. The Adzuna provider needs authorized
credentials for live job search. MongoDB must be reachable for resume/job
records, saved jobs, and match history. Job and resume indexing also needs the
existing Step 10 embedding model available to the backend.

Set `VITE_API_BASE_URL` in `ai-engine/frontend/.env` (see
`ai-engine/frontend/.env.example`), then start the services from their
directories:

```powershell
# Terminal 1: ai-engine
python -m uvicorn app.main:app --reload

# Terminal 2: ai-engine\frontend
npm run dev
```

The Vite development server proxies `/api` requests to `http://127.0.0.1:8000`,
so the browser does not need a cross-origin API URL during local development.
Set `VITE_API_BASE_URL` only when the API is hosted at another origin; configure
`SMARTAPPLY_CORS_ORIGINS` to allow that frontend origin.

## Persistence and evidence indexing

- Resume upload validates the `.pdf` filename and PDF signature (5 MB maximum),
  independent of browser-provided MIME type, parses it with the existing
  resume parser, assigns a candidate ID, and stores extracted text, structured
  resume fields, filename, and upload time. PII in resume content is persisted
  in configured MongoDB; raw text is not returned by the API.
- Structured resume and job data are passed to the existing Step 10 document
  preparation, chunking, embedding, and Chroma vector-store services. The
  index status and indexed chunk count are exposed by the API.
- Re-indexing a source upserts its current chunks and removes stale chunks for
  that same candidate or job. Resume and job metadata remain source-specific.
- If an otherwise valid resume cannot be indexed, the parsed record is still
  saved and the upload response reports `rag_status: "failed"` with a message.
  Job search reports a service error if results cannot be persisted or indexed.
- Saved jobs reference existing candidate and job records; unknown IDs return
  404. Match analyses preserve their ML result, explanation status, evidence,
  and source references in MongoDB.
- Chat questions use the existing candidate-filtered RAG endpoint. Job
  recommendations come from the configured provider and only receive scores
  after a successful call to the existing matching endpoint. A failed model
  or missing profile is shown as unavailable, never as a made-up score.
- The frontend conversation is held for the current page session; the backend
  does not expose a conversation-history API. Resume records, saved jobs, and
  match-analysis history continue to be persisted in MongoDB.

## API

All endpoints are served by the FastAPI application at `http://localhost:8000`.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/resume/upload` | Parse, persist, and index a PDF resume |
| `GET` | `/api/resume/{candidate_id}` | Load a persisted candidate resume |
| `GET` | `/api/jobs?query=...&location=...` | Search Adzuna; persist and index results |
| `GET` | `/api/jobs/{job_id}` | Load a persisted job and its RAG index status |
| `POST` | `/api/jobs/{job_id}/save` | Save an existing job for a candidate |
| `GET` | `/api/jobs/saved/{candidate_id}` | List saved jobs for a candidate |
| `DELETE` | `/api/jobs/saved/{candidate_id}/{job_id}` | Remove a saved job |
| `POST` | `/api/matching/analyze` | Run Step 11 ML+RAG and persist the analysis |
| `GET` | `/api/matching/history/{candidate_id}` | Retrieve recent analysis history |
| `POST` | `/api/rag/ask` | Ask an evidence-grounded career question |

Example match-analysis request:

```json
{
  "candidate_id": "candidate-<generated-id>",
  "job_id": "<provider-job-id>",
  "model_name": "random_forest"
}
```

The response contains the Step 11 structured analysis, including the selected
model and predicted class, experimental probability warning, engineered
features, separate resume/job evidence, source references, and explanation
generation status. If the matching endpoint cannot persist history, it returns
503 rather than silently reporting an unsaved success.

The browser stores only the active candidate ID in local storage. It does not
store resume contents, API credentials, or job records. The workspace provides
empty states rather than fabricated records.

## Model and identity limitations

The logistic-regression and random-forest models still rely on only eight
synthetic training records and a two-record test split. Their classifications
and scores remain experimental and are not validated hiring probabilities.
RAG explanations are separate from ML output and must be grounded in retrieved
evidence; missing or incomplete evidence is reported rather than invented.

The current application has no authentication or authorization. A candidate ID
is a record key, **not an access token**. Do not expose this deployment to
untrusted users or store real applicant data until authentication, ownership
checks, encryption, retention/deletion policy, and operational MongoDB security
are implemented and reviewed. Resume fields can contain personal data.

## Testing

From `ai-engine`:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q app scripts
python -m pip check
```

From `ai-engine/frontend`:

```powershell
npm test
npm run typecheck
npm run build
```

Tests use mocks/fakes for persistence, the job provider, and LLM calls. They do
not make paid API calls and do not require a running MongoDB instance. A local
MongoDB/Adzuna/LLM end-to-end check requires credentials and authorized test
data; no such external-service verification is implied by the mocked tests.
