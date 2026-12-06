# Step 8: text chunking and embedding generation

## What this stage does

This stage reads the prepared JSON documents from Step 7, splits each document
into overlapping text chunks, and generates one numerical vector per chunk. It
does not perform similarity search, insert vectors into a vector database, or
call an LLM.

The reusable components are:

- `app/services/chunking_service.py` for sentence-aware chunking and metadata.
- `app/services/chunk_embedding_service.py` for validating chunk text and
  delegating vector generation to the existing embedding service.
- `scripts/document_preparation/chunk_and_embed_documents.py` for reading and
  writing the pipeline artifacts.

The existing
`app/services/embedding_service.py` loads the configured Sentence Transformer
once through an LRU cache and supports batch embedding. The new stage reuses
that model loader and generation function instead of adding a second model
implementation.

## Chunking behavior

Chunking divides a long document into smaller, retrievable text passages.
Embedding a whole resume or job description as one unit can blur distinct
sections; chunks allow a later retrieval step to select relevant experience,
skills, responsibilities, or qualifications independently.

The requested defaults are **400 tokens per chunk** and **50 tokens of
overlap**. Sentence boundaries are preferred. If one sentence exceeds the
limit, the splitter tries clause boundaries and only then falls back to word
boundaries. Chunk overlap is retained at sentence boundaries, so it may differ
slightly from the exact requested overlap.

The standalone chunking service uses a documented approximation that counts
word-like sequences and punctuation separately; this is not character-count
chunking. The pipeline uses the configured Sentence Transformer tokenizer for
the actual subword token count. This avoids treating an estimated word count
as an exact model-token count.

### Model input limit

`sentence-transformers/all-MiniLM-L6-v2` normally has a maximum sequence length
of 256 tokens, including special tokens. The pipeline caps the requested
chunk-size target to the model's usable input limit (normally 254 text tokens)
so the embedding model does not silently truncate the tail of a 400-token
chunk. The manifest records both `chunk_size_requested` and
`chunk_size_effective`, along with the detected model limit. The overlap stays
at 50 by default. If a custom model exposes an unusually small context limit,
the pipeline reports an error rather than silently using an invalid overlap.

## Chunk metadata and identifiers

`chunks.json` stores an ordered JSON array. Each chunk preserves:

- `chunk_id`, `document_id`, and `chunk_index`
- `source_type` and the matching `candidate_id` or `job_id`
- `chunk_text` and the original document `title`
- The original structured `metadata` and `source`/provenance

Chunk IDs are stable SHA-256-derived identifiers based on the source document
ID, chunk index, and chunk text. Duplicate source document IDs and duplicate
chunk IDs are rejected.

## Embeddings

An embedding is a dense numerical vector representing semantic information in
a text passage. Sentence Transformers encode the chunk text with a transformer
and apply the model's sentence-level pooling to produce a fixed-size vector.

The default model is
`sentence-transformers/all-MiniLM-L6-v2`. It is a compact pretrained sentence
embedding model suitable for semantic-text workloads with lower compute and
storage costs than larger transformer models. Its pooled output has 384
dimensions because the MiniLM-L6 representation uses a 384-wide hidden
embedding. The dimensions are learned distributed features; an individual
dimension does not correspond directly to a particular word or skill.

The existing embedding service requests normalized vectors. The embedding
service wrapper verifies one finite 384-dimensional vector per input chunk.
`chunk_embedding_metadata.json` records the model name, package version when
available, dimensions, chunk count, chunk IDs in embedding-row order, token
limits, and artifact details. Therefore, row `i` in `chunk_embeddings.npy`
belongs to `embedding_row_chunk_ids[i]` in the manifest and the chunk with that
ID in `chunks.json`. Numerical vectors are kept out of the JSON chunk records.

## Output files

- `data/rag/chunks.json` — chunk text and preserved source/document metadata.
- `data/rag/chunk_embeddings.npy` — a `float32` NumPy matrix with shape
  `(chunk_count, 384)`.
- `data/rag/chunk_embedding_metadata.json` — model, tokenization, dimensions,
  and chunk-to-row alignment metadata.

The upcoming vector database stage can store each embedding with its chunk
text, chunk ID, and metadata. Retrieval can then return relevant source
passages. No database or similarity search is implemented here.

## Run

From the `ai-engine` directory:

```powershell
python -m scripts.document_preparation.chunk_and_embed_documents
```

To select input/output paths or chunk settings:

```powershell
python -m scripts.document_preparation.chunk_and_embed_documents `
  --input data\rag\prepared_documents.json `
  --output-dir data\rag `
  --chunk-size 400 `
  --chunk-overlap 50
```

If `prepared_documents.json` is empty, the command writes `chunks.json` as
`[]`, saves `chunk_embeddings.npy` with shape `(0, 384)`, writes a metadata
manifest, prints a clear message, and does not load the model. The current
repository has no persisted real resume/job documents; the synthetic ML
examples are not copied into this RAG pipeline.
