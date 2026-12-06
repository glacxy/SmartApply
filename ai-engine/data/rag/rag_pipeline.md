# Step 10: RAG retrieval and LLM integration

## What this pipeline does

Retrieval-Augmented Generation (RAG) first finds relevant source material and
then asks a language model to answer using that material. SmartApply uses
prepared resume/job documents, their Step 8 chunks and embeddings, and the
persistent Step 9 ChromaDB collection. It does not create or regenerate
document embeddings during a query.

The pipeline keeps query embedding, ChromaDB retrieval, context formatting,
LLM provider calls, and FastAPI orchestration in separate services. ChromaDB
uses cosine distance. Returned `similarity` is calculated as `1 - distance`;
the original `distance` is also included.

## Retrieval

`POST /api/rag/ask` validates the question and optional filters, embeds the
question with the existing cached
`sentence-transformers/all-MiniLM-L6-v2` model, validates its 384 dimensions,
and searches `smartapply_documents`. The default `top_k` is 5 and requests
may select 1–20 results.

Filters may include `source_type` (`resume` or `job`), `candidate_id`, and
`job_id`. When more than one filter is supplied they are combined with AND.
The response contains chunk text and IDs, metadata, distance/similarity,
source references, provider/model, and retrieval metadata.

If the collection has no records, the query embedder and LLM are not invoked.
The API returns an explicit no-evidence answer, empty references, and
`generation_status: "skipped_no_context"`. This is the current state of the
collection: Step 8 has no prepared documents or chunks and Step 9 has ingested
zero records. No current response should be interpreted as retrieval from a
real resume or job.

## Context and grounded answers

Retrieved chunks are serialized as JSON context with chunk/document IDs,
source type, available candidate/job IDs, title, text, and stored metadata.
The system prompt treats retrieved text as evidence rather than instructions,
distinguishes candidate facts from job requirements, prohibits invented
qualifications, and requests explicit statements of missing evidence plus
chunk/document citations.

Structured `source_references` are returned separately from generated text so
clients can inspect the evidence even if a model omits a citation. RAG cannot
guarantee that a language model follows its prompt; generated answers should
be reviewed for high-impact hiring decisions.

## LLM provider configuration

The initial provider is an OpenAI-compatible chat-completions API implemented
with `httpx`. Provider calls occur only when retrieval returns context. The
provider is selected by `LLM_PROVIDER`; the current supported value is
`openai_compatible`. The provider interface can be replaced without changing
retrieval or orchestration.

Set these variables in the process environment or a local, untracked `.env`
file:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `openai_compatible` | Provider implementation |
| `LLM_MODEL` | `gpt-4o-mini` | Chat-completion model name |
| `LLM_API_KEY` | (required when context is found) | Provider credential |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API base URL |
| `LLM_TEMPERATURE` | `0.2` | Generation temperature (0–2) |
| `LLM_MAX_TOKENS` | `500` | Maximum generated tokens (1–8192) |
| `LLM_TIMEOUT_SECONDS` | `30` | Provider request timeout (1–120 seconds) |

Missing credentials produce a clear HTTP 503 configuration error; provider
failures produce HTTP 502. Credentials and provider response bodies are not
included in error messages or API responses. The service does not make an LLM
request when no context was retrieved. When real resume/job content is
retrieved, that content is sent to the configured provider; configure a
provider only when permitted by the applicable user consent, privacy, and
data-handling requirements.

## API

Request:

```json
{
  "question": "Which required skills am I missing?",
  "candidate_id": "candidate-001",
  "job_id": "job-001",
  "top_k": 5
}
```

`source_type` is also available as an optional filter. Questions are limited
to 2,000 characters, identifiers to 200 characters, and `top_k` to 1–20.

The following response illustrates the actual empty-collection behavior; it
does not claim a real resume or job was retrieved:

```json
{
  "question": "Which required skills am I missing?",
  "answer": "I could not find relevant resume or job information in the indexed documents, so I cannot answer from the available evidence.",
  "retrieved_chunks": [],
  "source_references": [],
  "provider": null,
  "model": null,
  "generation_status": "skipped_no_context",
  "retrieval_metadata": {
    "collection_name": "smartapply_documents",
    "collection_count": 0,
    "result_count": 0,
    "top_k": 5,
    "filters": {
      "candidate_id": "candidate-001",
      "job_id": "job-001"
    },
    "distance_metric": "cosine"
  }
}
```

For a non-empty collection, each `retrieved_chunks` entry includes `chunk_id`,
`document_id`, `chunk_text`, metadata, `distance`, and `similarity`.
`source_references` lists the associated chunk/document IDs and available
resume/job identifiers.

## Run and test

From the `ai-engine` directory:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Run focused RAG tests without paid API calls:

```powershell
python -m unittest discover -s tests -p "test_rag_pipeline.py"
```

Run the complete suite:

```powershell
python -m unittest discover -s tests
```

Tests use temporary ChromaDB stores, mocked query embeddings, a fake LLM, and
an `httpx` mock transport. They do not send prompts to a paid or external
provider.
