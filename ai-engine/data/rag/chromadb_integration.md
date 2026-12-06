# Step 9: ChromaDB vector database integration

## Architecture

The ingestion script reads Step 8 artifacts:

- `chunks.json` contains each chunk's original `chunk_id`, text, identifiers,
  title, metadata, and source provenance.
- `chunk_embeddings.npy` contains the numeric vectors.
- `chunk_embedding_metadata.json` maps each embedding row to its `chunk_id`.

Before any writes, ingestion validates chunk IDs, row mapping, record counts,
finite values, and the expected 384 dimensions. If the manifest row order
differs from `chunks.json`, the vectors are explicitly reordered by chunk ID.
No embedding model is loaded and no embeddings are regenerated in Step 9.

The persistent collection uses the existing chunk ID as the Chroma record ID,
the original chunk text as its document, the supplied vector as its embedding,
and scalar metadata for filtering/inspection. Nested original metadata and
source provenance are also retained as JSON strings in Chroma metadata fields
because Chroma metadata values cannot be nested objects or arrays.

## Why ChromaDB

A vector database stores vector embeddings alongside their source text and
metadata. SmartApply uses ChromaDB's local persistent client to keep the
Step 8 vectors and chunks available across process restarts without requiring
an external database service. This step only stores and manages records; it
does not implement similarity search or a RAG retrieval flow.

The collection is named `smartapply_documents` and uses the `cosine` distance
metric. Cosine similarity measures the angle between vectors; vectors pointing
in similar directions have high cosine similarity. Chroma ranks cosine
*distance* (commonly `1 - cosine similarity`), where smaller values indicate
closer vectors. Step 9 does not query or rank vectors.

## Persistent database and artifacts

The default database directory is:

```text
data/rag/chroma_db/
```

The directory is created automatically and is ignored by Git. Chroma writes
its own local persistence files there. Keep this directory between
application runs to retain the collection; deleting it removes the local
database.

Step 8's artifacts remain separate:

```text
data/rag/chunks.json
data/rag/chunk_embeddings.npy
data/rag/chunk_embedding_metadata.json
```

## Ingest

From the `ai-engine` directory:

```powershell
python -m pip install -r requirements.txt
python -m scripts.vector_store.ingest_chunks
```

Optional path/name overrides:

```powershell
python -m scripts.vector_store.ingest_chunks `
  --chunks data\rag\chunks.json `
  --embeddings data\rag\chunk_embeddings.npy `
  --embedding-metadata data\rag\chunk_embedding_metadata.json `
  --db-path data\rag\chroma_db `
  --collection smartapply_documents
```

Ingestion uses Chroma `upsert` with the original chunk IDs. Re-running the
same inputs updates those IDs rather than adding duplicate records. The
service also provides explicit update, lookup, existence, count, and delete
operations for maintenance.

If there are no chunks, ingestion still initializes or retrieves the
persistent cosine collection, inserts nothing, and prints the current count.
It does not create placeholder records or vectors.

## Inspect the collection

Use the reusable service from the `ai-engine` directory:

```powershell
python -c "from app.services.vector_store_service import ChromaVectorStore; store=ChromaVectorStore(); print('count:', store.count()); print('collection:', store.collection_name)"
```

Retrieve an existing item by its Step 8 chunk ID:

```powershell
python -c "from app.services.vector_store_service import ChromaVectorStore; store=ChromaVectorStore(); print(store.get_by_id('chunk-id-from-chunks.json'))"
```

Returned metadata includes scalar fields such as `source_type`, `document_id`,
`chunk_index`, and `title`, plus `original_metadata_json` and
`source_provenance_json` for the complete original structured values. A
resume's `candidate_id` or a job's `job_id` is preserved when present.

## Stored record shape

The following is a schema example only; it is not a real or stored SmartApply
record:

```json
{
  "id": "<original Step 8 chunk_id>",
  "document": "<original chunk_text>",
  "embedding": ["<384 numeric values stored by Chroma>"],
  "metadata": {
    "document_id": "<Step 7 document ID>",
    "source_type": "resume",
    "candidate_id": "<pseudonymous candidate ID>",
    "chunk_index": 0,
    "title": "Resume",
    "original_metadata_json": "{\"skills\":[\"<skill>\"]}",
    "source_provenance_json": "{\"source_system\":\"SmartApply\"}"
  }
}
```

## Current repository state

The current Step 8 files contain zero chunks and a `(0, 384)` embedding
matrix. The ingestion command therefore initializes the persistent collection
but stores no records. No synthetic ML examples or fabricated resume/job
records are ingested.
