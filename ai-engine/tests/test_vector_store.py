import gc
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.services.chunking_service import DocumentChunk
from app.services.embedding_service import EMBEDDING_DIMENSIONS
from app.services.vector_store_service import (
    COLLECTION_NAME,
    ChromaVectorStore,
    VectorStoreError,
)
from scripts.vector_store.ingest_chunks import (
    IngestionError,
    align_embeddings_to_chunks,
    ingest_chunk_artifacts,
)


def make_chunk(
    chunk_id="chunk-resume-1",
    source_type="resume",
):
    resume = source_type == "resume"
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="document-{}".format(source_type),
        source_type=source_type,
        candidate_id="candidate-test" if resume else None,
        job_id=None if resume else "job-test",
        chunk_index=0,
        chunk_text="Fixture chunk content.",
        title="Resume" if resume else "Backend Engineer",
        metadata={
            "skills": ["Python", "FastAPI"],
            "details": {"level": "senior"},
        },
        source={
            "provider": "test-provider",
            "provenance": {"reference": "opaque-test-reference"},
        },
    )


def vector(value):
    result = np.zeros(EMBEDDING_DIMENSIONS, dtype=np.float32)
    result[0] = value
    return result


class ChromaVectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "chroma"
        self.store = ChromaVectorStore(self.database_path)

    def tearDown(self):
        if self.store is not None:
            self.store.close()
            self.store = None
        gc.collect()
        self.temporary_directory.cleanup()

    def test_persistent_client_and_cosine_collection(self):
        self.assertTrue(self.database_path.exists())
        self.assertEqual(self.store.collection_name, COLLECTION_NAME)
        self.assertEqual(
            self.store.collection.metadata["hnsw:space"],
            "cosine",
        )

    def test_upsert_retrieval_count_and_duplicate_ingestion(self):
        chunk = make_chunk()
        embeddings = np.asarray([vector(1.0)])

        self.assertEqual(self.store.upsert_chunks([chunk], embeddings), 1)
        self.assertEqual(self.store.count(), 1)
        self.assertTrue(self.store.exists(chunk.chunk_id))
        record = self.store.get_by_id(chunk.chunk_id)
        self.assertEqual(record["chunk_id"], chunk.chunk_id)
        self.assertEqual(record["document"], chunk.chunk_text)
        self.assertEqual(len(record["embedding"]), EMBEDDING_DIMENSIONS)

        self.assertEqual(self.store.upsert_chunks([chunk], embeddings), 1)
        self.assertEqual(self.store.count(), 1)

    def test_metadata_preserves_resume_and_job_fields(self):
        resume_chunk = make_chunk("chunk-resume-meta", "resume")
        job_chunk = make_chunk("chunk-job-meta", "job")
        self.store.upsert_chunks(
            [resume_chunk, job_chunk],
            np.asarray([vector(1.0), vector(0.5)]),
        )

        resume = self.store.get_by_id(resume_chunk.chunk_id)
        job = self.store.get_by_id(job_chunk.chunk_id)
        resume_metadata = resume["metadata"]
        job_metadata = job["metadata"]
        self.assertEqual(resume_metadata["candidate_id"], "candidate-test")
        self.assertEqual(resume_metadata["source_type"], "resume")
        self.assertEqual(
            json.loads(resume_metadata["original_metadata_json"]),
            resume_chunk.metadata,
        )
        self.assertEqual(
            json.loads(resume_metadata["source_provenance_json"]),
            resume_chunk.source,
        )
        self.assertEqual(job_metadata["job_id"], "job-test")
        self.assertEqual(job_metadata["source_type"], "job")

    def test_invalid_embedding_dimensions_are_rejected(self):
        with self.assertRaisesRegex(VectorStoreError, "shape"):
            self.store.upsert_chunks(
                [make_chunk()],
                np.zeros((1, EMBEDDING_DIMENSIONS - 1), dtype=np.float32),
            )

    def test_update_existing_record_and_missing_update(self):
        original = make_chunk()
        self.store.upsert_chunks([original], np.asarray([vector(1.0)]))
        updated = original.model_copy(
            update={"chunk_text": "Updated fixture text."}
        )

        self.store.update_chunk(updated, vector(0.75))
        self.assertEqual(
            self.store.get_by_id(updated.chunk_id)["document"],
            "Updated fixture text.",
        )
        with self.assertRaisesRegex(VectorStoreError, "missing chunk_id"):
            self.store.update_chunk(
                make_chunk("missing-chunk"),
                vector(0.2),
            )

    def test_empty_upsert_does_not_create_records(self):
        self.assertEqual(
            self.store.upsert_chunks(
                [],
                np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32),
            ),
            0,
        )
        self.assertEqual(self.store.count(), 0)

    def test_record_survives_client_restart(self):
        chunk = make_chunk()
        self.store.upsert_chunks([chunk], np.asarray([vector(1.0)]))
        database_path = str(self.database_path)
        self.store.close()
        self.store = None
        del self.store
        gc.collect()

        verification_script = (
            "import json,sys; "
            "from app.services.vector_store_service import ChromaVectorStore; "
            "store=ChromaVectorStore(sys.argv[1]); "
            "record=store.get_by_id('chunk-resume-1'); "
            "print(json.dumps({'count':store.count(),'record':record is not None,"
            "'dimensions':len(record['embedding']) if record else 0}))"
        )
        result = subprocess.run(
            [sys.executable, "-c", verification_script, database_path],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        persisted = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(persisted["count"], 1)
        self.assertTrue(persisted["record"])
        self.assertEqual(persisted["dimensions"], EMBEDDING_DIMENSIONS)
        self.store = ChromaVectorStore(self.database_path)


class ChunkIngestionTests(unittest.TestCase):
    def test_embedding_mapping_reorders_vectors_to_chunk_ids(self):
        chunks = [
            make_chunk("chunk-one", "resume").model_dump(mode="json"),
            make_chunk("chunk-two", "job").model_dump(mode="json"),
        ]
        embeddings = np.asarray([vector(2.0), vector(1.0)])
        metadata = {
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
            "chunk_count": 2,
            "embedding_row_chunk_ids": ["chunk-two", "chunk-one"],
        }

        prepared, aligned = align_embeddings_to_chunks(chunks, embeddings, metadata)

        self.assertEqual([chunk.chunk_id for chunk in prepared], ["chunk-one", "chunk-two"])
        self.assertEqual(aligned[:, 0].tolist(), [1.0, 2.0])

    def test_mismatched_mapping_and_dimensions_are_rejected(self):
        chunk = make_chunk().model_dump(mode="json")
        with self.subTest("wrong id"):
            with self.assertRaisesRegex(IngestionError, "do not exactly match"):
                align_embeddings_to_chunks(
                    [chunk],
                    np.asarray([vector(1.0)]),
                    {
                        "embedding_dimensions": EMBEDDING_DIMENSIONS,
                        "embedding_row_chunk_ids": ["different-id"],
                    },
                )
        with self.subTest("wrong dimension"):
            with self.assertRaisesRegex(IngestionError, "dimension"):
                align_embeddings_to_chunks(
                    [chunk],
                    np.zeros((1, EMBEDDING_DIMENSIONS), dtype=np.float32),
                    {
                        "embedding_dimensions": EMBEDDING_DIMENSIONS - 1,
                        "embedding_row_chunk_ids": [chunk["chunk_id"]],
                    },
                )

    def test_empty_ingestion_initializes_collection_without_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chunks_path = root / "chunks.json"
            embeddings_path = root / "embeddings.npy"
            metadata_path = root / "metadata.json"
            chunks_path.write_text("[]", encoding="utf-8")
            np.save(
                embeddings_path,
                np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32),
                allow_pickle=False,
            )
            metadata_path.write_text(
                json.dumps(
                    {
                        "embedding_dimensions": EMBEDDING_DIMENSIONS,
                        "chunk_count": 0,
                        "embedding_row_chunk_ids": [],
                    }
                ),
                encoding="utf-8",
            )

            result = ingest_chunk_artifacts(
                chunks_path=chunks_path,
                embeddings_path=embeddings_path,
                embedding_metadata_path=metadata_path,
                persist_directory=root / "vector-db",
            )

        self.assertEqual(result["chunk_count"], 0)
        self.assertEqual(result["count_after"], 0)
        self.assertEqual(result["collection_name"], COLLECTION_NAME)

    def test_ingestion_is_idempotent(self):
        chunk = make_chunk()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chunks_path = root / "chunks.json"
            embeddings_path = root / "embeddings.npy"
            metadata_path = root / "metadata.json"
            chunks_path.write_text(
                json.dumps([chunk.model_dump(mode="json")]),
                encoding="utf-8",
            )
            np.save(
                embeddings_path,
                np.asarray([vector(1.0)]),
                allow_pickle=False,
            )
            metadata_path.write_text(
                json.dumps(
                    {
                        "embedding_dimensions": EMBEDDING_DIMENSIONS,
                        "chunk_count": 1,
                        "embedding_row_chunk_ids": [chunk.chunk_id],
                    }
                ),
                encoding="utf-8",
            )
            store = ChromaVectorStore(root / "vector-db")
            first = ingest_chunk_artifacts(
                chunks_path,
                embeddings_path,
                metadata_path,
                vector_store=store,
            )
            second = ingest_chunk_artifacts(
                chunks_path,
                embeddings_path,
                metadata_path,
                vector_store=store,
            )
            store.close()

        self.assertEqual(first["count_after"], 1)
        self.assertEqual(second["count_after"], 1)
        self.assertEqual(second["upserted_count"], 1)


if __name__ == "__main__":
    unittest.main()
