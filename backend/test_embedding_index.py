import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from backend.embedding_index import (
    FORMAT_VERSION,
    MODEL,
    load_embedding_index,
    write_embedding_index,
)
from ml.evaluation import retrieval


class EmbeddingIndexTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "index.json.gz"
        self.work: retrieval.Work = {
            "id": 42,
            "title": "Приклад",
            "source": "https://example.org",
            "text": "Перша частина." * 70 + "\nВідповідь друга частина.",
        }
        self.chunks = retrieval.build_chunks([self.work])
        self.corpus_sha256 = hashlib.sha256(b"corpus").hexdigest()
        self.vectors = [
            [1.0, 0.0] if index == 0 else [0.0, 1.0]
            for index, _ in enumerate(self.chunks)
        ]
        write_embedding_index(
            self.path,
            model_name=MODEL,
            model_digest="model-v1",
            corpus_sha256=self.corpus_sha256,
            chunks=self.chunks,
            vectors=self.vectors,
        )

    def test_index_round_trips_with_corpus_keys_and_normalized_vectors(self):
        index = load_embedding_index(
            self.path,
            expected_corpus_sha256=self.corpus_sha256,
            expected_chunks=self.chunks,
        )
        self.assertEqual(index.model, MODEL)
        self.assertEqual(index.model_digest, "model-v1")
        self.assertEqual(index.corpus_sha256, self.corpus_sha256)
        self.assertEqual(index.dimensions, 2)
        self.assertEqual(len(index.vectors), len(self.chunks))
        self.assertEqual(index.vectors[(42, 0, self.chunks[0]["end_char"])], [1.0, 0.0])

    def test_loader_rejects_corpus_mismatch(self):
        with self.assertRaisesRegex(ValueError, "corpus"):
            load_embedding_index(
                self.path,
                expected_corpus_sha256="different",
                expected_chunks=self.chunks,
            )

    def test_loader_rejects_incomplete_index(self):
        payload = {
            "format_version": FORMAT_VERSION,
            "model": MODEL,
            "model_digest": "model-v1",
            "corpus_sha256": self.corpus_sha256,
            "dimensions": 2,
            "vectors": [],
        }
        with gzip.open(self.path, "wt", encoding="utf-8") as index_file:
            json.dump(payload, index_file)
        with self.assertRaisesRegex(ValueError, "chunk count"):
            load_embedding_index(
                self.path,
                expected_corpus_sha256=self.corpus_sha256,
                expected_chunks=self.chunks,
            )

    def test_writer_rejects_inconsistent_vectors_and_existing_output(self):
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            write_embedding_index(
                self.path,
                model_name=MODEL,
                model_digest="model-v1",
                corpus_sha256=self.corpus_sha256,
                chunks=self.chunks,
                vectors=self.vectors,
            )
        with self.assertRaisesRegex(ValueError, "counts differ"):
            write_embedding_index(
                Path(self.directory.name) / "other.json.gz",
                model_name=MODEL,
                model_digest="model-v1",
                corpus_sha256=self.corpus_sha256,
                chunks=self.chunks,
                vectors=[],
            )

    def test_writer_can_atomically_replace_index_when_requested(self):
        dimensions = write_embedding_index(
            self.path,
            model_name=MODEL,
            model_digest="model-v2",
            corpus_sha256=self.corpus_sha256,
            chunks=self.chunks,
            vectors=self.vectors,
            overwrite=True,
        )
        index = load_embedding_index(
            self.path,
            expected_corpus_sha256=self.corpus_sha256,
            expected_chunks=self.chunks,
        )
        self.assertEqual(dimensions, 2)
        self.assertEqual(index.model_digest, "model-v2")


if __name__ == "__main__":
    unittest.main()
