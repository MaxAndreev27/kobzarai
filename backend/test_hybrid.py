import unittest
from unittest.mock import Mock, patch

from backend.embedding_index import EmbeddingIndex, chunk_key
from backend.hybrid import HybridSearch
from ml.evaluation import compare_retrieval, retrieval


class HybridSearchTests(unittest.TestCase):
    def setUp(self):
        self.work: retrieval.Work = {
            "id": 1,
            "title": "Приклад",
            "source": "https://example.org",
            "text": "Перша частина." * 70 + "\nВідповідь друга частина.",
        }
        self.chunks = retrieval.build_chunks([self.work])
        self.index = EmbeddingIndex(
            model=compare_retrieval.MODEL,
            model_digest="v1",
            corpus_sha256="corpus",
            dimensions=2,
            vectors={
                chunk_key(chunk): (
                    [1.0, 0.0]
                    if "Відповідь друга частина." in chunk["text"]
                    else [0.0, 1.0]
                )
                for chunk in self.chunks
            },
        )

    def test_dense_retrieval_uses_precomputed_vectors_without_lexical_match(self):
        search = HybridSearch(self.index)
        with (
            patch.object(search, "_model_digest", return_value="v1"),
            patch.object(search, "_embed", return_value=[[1.0, 0.0]]) as embed,
        ):
            for _ in range(2):
                hits = search.search("запит без збігу", self.work, self.chunks)
                self.assertIn("Відповідь друга частина.", hits[0]["chunk"]["text"])
        self.assertEqual(embed.call_count, 2)
        embed.assert_called_with(["запит без збігу"])

    def test_model_digest_mismatch_rejects_precomputed_index(self):
        search = HybridSearch(self.index)
        with (
            patch.object(search, "_model_digest", return_value="new"),
            patch.object(search, "_embed") as embed,
            self.assertRaisesRegex(ValueError, "does not match"),
        ):
            search.search("запит", self.work, self.chunks)
        embed.assert_not_called()

    def test_missing_chunk_embedding_is_an_error(self):
        missing = dict(self.index.vectors)
        missing.pop(chunk_key(self.chunks[0]))
        index = EmbeddingIndex(
            model=self.index.model,
            model_digest=self.index.model_digest,
            corpus_sha256=self.index.corpus_sha256,
            dimensions=self.index.dimensions,
            vectors=missing,
        )
        search = HybridSearch(index)
        with (
            patch.object(search, "_model_digest", return_value="v1"),
            patch.object(search, "_embed") as embed,
            self.assertRaisesRegex(ValueError, "missing"),
        ):
            search.search("запит", self.work, self.chunks)
        embed.assert_not_called()

    def test_embed_rejects_bad_vectors(self):
        response = Mock()
        response.json.return_value = {"embeddings": [[0.0, 0.0]]}
        with (
            patch("backend.hybrid.requests.post", return_value=response),
            self.assertRaises(ValueError),
        ):
            HybridSearch(self.index)._embed(["запит"])

    def test_malformed_ollama_responses_raise_error(self):
        response = Mock()
        for payload in (None, {}, {"models": [None]}, {"models": [{"name": 1}]}):
            with (
                self.subTest(payload=payload),
                patch("backend.hybrid.requests.get", return_value=response),
                self.assertRaises((ValueError, TypeError)),
            ):
                response.json.return_value = payload
                HybridSearch(self.index)._model_digest()
        for payload in (None, {}, {"embeddings": None}):
            with (
                self.subTest(payload=payload),
                patch("backend.hybrid.requests.post", return_value=response),
                self.assertRaises(TypeError),
            ):
                response.json.return_value = payload
                HybridSearch(self.index)._embed(["запит"])

    def test_changing_model_during_request_is_an_error(self):
        search = HybridSearch(self.index)
        with (
            patch.object(search, "_model_digest", side_effect=["v1", "new"]),
            patch.object(search, "_embed", return_value=[[1.0, 0.0]]) as embed,
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            search.search("запит", self.work, self.chunks)
        embed.assert_called_once_with(["запит"])


if __name__ == "__main__":
    unittest.main()
