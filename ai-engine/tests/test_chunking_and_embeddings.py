import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.services.chunk_embedding_service import (
    ChunkEmbeddingError,
    generate_chunk_embeddings,
)
from app.services.chunking_service import (
    ChunkingError,
    DocumentChunk,
    approximate_token_count,
    chunk_document,
    chunk_documents,
)
from app.services.document_preparation_service import PreparedDocument
from scripts.document_preparation.chunk_and_embed_documents import (
    run_chunk_embedding_pipeline,
)


def make_document(content):
    return PreparedDocument(
        document_id="resume-test-doc",
        source_type="resume",
        candidate_id="candidate-test-id",
        title="Resume",
        content=content,
        metadata={"skills": ["Python"], "nested": {"level": "senior"}},
        source={"source_system": "test", "provenance": {"ref": "opaque-ref"}},
    )


class ChunkingTests(unittest.TestCase):
    def test_short_document_produces_one_chunk(self):
        chunks = chunk_document(make_document("Python developer with API experience."))

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_index, 0)
        self.assertIn("Python developer", chunks[0].chunk_text)

    def test_long_document_is_split_at_sentence_boundaries(self):
        content = (
            "First sentence has four tokens. "
            "Second sentence has four tokens. "
            "Third sentence has four tokens. "
            "Fourth sentence has four tokens."
        )
        chunks = chunk_document(make_document(content), chunk_size=9, chunk_overlap=2)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(
                chunk.chunk_text.endswith(".")
                for chunk in chunks[:-1]
            )
        )

    def test_chunk_overlap_reuses_previous_sentence(self):
        content = (
            "One two three. Four five six. Seven eight nine. "
            "Ten eleven twelve."
        )
        chunks = chunk_document(
            make_document(content),
            chunk_size=8,
            chunk_overlap=4,
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertIn("Four five six.", chunks[0].chunk_text)
        self.assertTrue(chunks[1].chunk_text.startswith("Four five six."))

    def test_chunk_preserves_document_metadata_and_provenance(self):
        chunk = chunk_document(make_document("Python and FastAPI."))[0]

        self.assertEqual(chunk.source_type, "resume")
        self.assertEqual(chunk.candidate_id, "candidate-test-id")
        self.assertIsNone(chunk.job_id)
        self.assertEqual(chunk.title, "Resume")
        self.assertEqual(chunk.metadata["skills"], ["Python"])
        self.assertEqual(chunk.metadata["nested"]["level"], "senior")
        self.assertEqual(chunk.source["provenance"]["ref"], "opaque-ref")

    def test_chunk_ids_are_stable_and_unique(self):
        document = make_document("First sentence. Second sentence. Third sentence.")
        first_run = chunk_document(document, chunk_size=5, chunk_overlap=1)
        second_run = chunk_document(document, chunk_size=5, chunk_overlap=1)

        self.assertEqual(
            [chunk.chunk_id for chunk in first_run],
            [chunk.chunk_id for chunk in second_run],
        )
        self.assertEqual(
            len({chunk.chunk_id for chunk in first_run}),
            len(first_run),
        )

    def test_empty_document_and_duplicate_document_ids_are_rejected(self):
        invalid = make_document("Not empty.").model_dump()
        invalid["content"] = "   "
        with self.assertRaisesRegex(ChunkingError, "empty content"):
            chunk_document(invalid)

        with self.assertRaisesRegex(ChunkingError, "Duplicate prepared document_id"):
            chunk_documents([make_document("A sentence."), make_document("Another.")])


class ChunkEmbeddingTests(unittest.TestCase):
    @patch("app.services.chunk_embedding_service.generate_embeddings")
    def test_embedding_dimensions_and_chunk_count_are_validated(self, generate):
        chunks = [
            DocumentChunk(
                chunk_id="chunk-one",
                document_id="resume-test-doc",
                source_type="resume",
                candidate_id="candidate-test-id",
                chunk_index=0,
                chunk_text="First chunk.",
                title="Resume",
                metadata={},
                source={},
            ),
            DocumentChunk(
                chunk_id="chunk-two",
                document_id="resume-test-doc",
                source_type="resume",
                candidate_id="candidate-test-id",
                chunk_index=1,
                chunk_text="Second chunk.",
                title="Resume",
                metadata={},
                source={},
            ),
        ]
        generate.return_value = [[0.1] * 384, [0.2] * 384]

        embeddings = generate_chunk_embeddings(chunks)

        self.assertEqual(embeddings.shape, (2, 384))
        self.assertTrue(np.isfinite(embeddings).all())
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(generate.call_args.args[0], ["First chunk.", "Second chunk."])

        with self.subTest("wrong dimension"):
            generate.return_value = [[0.1] * 383, [0.2] * 383]
            with self.assertRaisesRegex(ChunkEmbeddingError, "Embedding shape"):
                generate_chunk_embeddings(chunks)

        with self.subTest("wrong number of embeddings"):
            generate.return_value = [[0.1] * 384]
            with self.assertRaisesRegex(ChunkEmbeddingError, "Embedding shape"):
                generate_chunk_embeddings(chunks)

    def test_empty_pipeline_writes_empty_artifacts_without_loading_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "prepared_documents.json"
            output_dir = root / "output"
            input_path.write_text(json.dumps([]), encoding="utf-8")

            with patch(
                "scripts.document_preparation.chunk_and_embed_documents.get_embedding_model",
                side_effect=AssertionError("model should not be loaded"),
            ), patch(
                "scripts.document_preparation.chunk_and_embed_documents.get_embedding_model_name",
                side_effect=AssertionError("model configuration is not needed"),
            ), patch(
                "scripts.document_preparation.chunk_and_embed_documents.generate_chunk_embeddings",
                side_effect=AssertionError("embedding should not run"),
            ):
                result = run_chunk_embedding_pipeline(input_path, output_dir)

            chunks = json.loads((output_dir / "chunks.json").read_text("utf-8"))
            embeddings = np.load(output_dir / "chunk_embeddings.npy", allow_pickle=False)
            metadata = json.loads(
                (output_dir / "chunk_embedding_metadata.json").read_text("utf-8")
            )

        self.assertEqual(chunks, [])
        self.assertEqual(embeddings.shape, (0, 384))
        self.assertEqual(metadata["chunk_count"], 0)
        self.assertIsNone(metadata["chunk_size_effective"])
        self.assertEqual(metadata["embedding_row_chunk_ids"], [])
        self.assertEqual(result["metadata"]["prepared_document_count"], 0)

    def test_pipeline_caps_chunks_to_model_context_and_preserves_row_mapping(self):
        class FakeTokenizer:
            def num_special_tokens_to_add(self, pair=False):
                return 2

            def encode(self, text, add_special_tokens=False, truncation=False):
                return list(range(approximate_token_count(text)))

        class FakeTransformer:
            tokenizer = FakeTokenizer()

        class FakeModel:
            max_seq_length = 10

            def _first_module(self):
                return FakeTransformer()

        document = make_document(
            "Sentence one. Sentence two. Sentence three. Sentence four."
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "prepared_documents.json"
            output_dir = root / "output"
            input_path.write_text(
                json.dumps([document.model_dump(mode="json", exclude_none=True)]),
                encoding="utf-8",
            )
            with patch(
                "scripts.document_preparation.chunk_and_embed_documents.get_embedding_model",
                return_value=FakeModel(),
            ) as get_model, patch(
                "scripts.document_preparation.chunk_and_embed_documents.get_embedding_model_name",
                return_value="sentence-transformers/all-MiniLM-L6-v2",
            ), patch(
                "scripts.document_preparation.chunk_and_embed_documents.generate_chunk_embeddings",
                side_effect=lambda chunks: np.full(
                    (len(chunks), 384),
                    1 / np.sqrt(384),
                    dtype=np.float32,
                ),
            ):
                result = run_chunk_embedding_pipeline(
                    input_path,
                    output_dir,
                    chunk_size=400,
                    chunk_overlap=2,
                )

            chunks = json.loads((output_dir / "chunks.json").read_text("utf-8"))
            embeddings = np.load(output_dir / "chunk_embeddings.npy", allow_pickle=False)
            metadata = json.loads(
                (output_dir / "chunk_embedding_metadata.json").read_text("utf-8")
            )

        self.assertEqual(get_model.call_count, 1)
        self.assertEqual(metadata["chunk_size_requested"], 400)
        self.assertEqual(metadata["chunk_size_effective"], 8)
        self.assertEqual(len(chunks), len(embeddings))
        self.assertEqual(
            metadata["embedding_row_chunk_ids"],
            [chunk["chunk_id"] for chunk in chunks],
        )
        self.assertEqual(result["metadata"]["model_max_sequence_length"], 10)


if __name__ == "__main__":
    unittest.main()
