"""Optional lexical and dense retrieval using a precomputed chunk index."""

import requests

from backend.embedding_index import EmbeddingIndex, get_model_digest
from ml.evaluation import compare_retrieval as comparison
from ml.evaluation import evaluate_hybrid, retrieval

API = "http://127.0.0.1:11434/api"
MODEL = comparison.MODEL


class HybridSearch:
    def __init__(self, index: EmbeddingIndex) -> None:
        self.index = index

    def _model_digest(self) -> str:
        return get_model_digest(MODEL)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), comparison.BATCH_SIZE):
            batch = texts[start : start + comparison.BATCH_SIZE]
            response = requests.post(
                f"{API}/embed",
                json={
                    "model": MODEL,
                    "input": batch,
                    "truncate": False,
                    "keep_alive": "10m",
                    "options": comparison.OPTIONS,
                },
                timeout=(10, 300),
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(
                payload.get("embeddings"), list
            ):
                raise TypeError("Invalid Ollama embeddings response")
            raw = payload["embeddings"]
            if len(raw) != len(batch):
                raise ValueError("Unexpected number of embeddings")
            for vector in raw:
                if not isinstance(vector, list) or any(
                    not isinstance(value, (int, float)) or isinstance(value, bool)
                    for value in vector
                ):
                    raise ValueError("Invalid embedding")
                vectors.append(comparison.normalize_vector(vector))
        return vectors

    def search(
        self,
        query: str,
        work: retrieval.Work,
        chunks: list[retrieval.Chunk],
    ) -> list[retrieval.SearchHit]:
        candidates = [chunk for chunk in chunks if chunk["id"] == work["id"]]
        if not candidates:
            return []
        digest = self._model_digest()
        if digest != self.index.model_digest:
            raise ValueError("Embedding model does not match the precomputed index")
        vectors = []
        for chunk in candidates:
            key = (chunk["id"], chunk["start_char"], chunk["end_char"])
            vector = self.index.vectors.get(key)
            if vector is None:
                raise ValueError(
                    "Chunk is missing from the precomputed embedding index"
                )
            vectors.append(vector)
        query_vector = self._embed([query])[0]
        if self._model_digest() != digest:
            raise ValueError("Embedding model changed during retrieval")
        lexical = retrieval.search_chunks(
            query,
            candidates,
            work_id=work["id"],
            exclude_title=work["title"],
            top_k=len(candidates),
        )
        dense = comparison.rank_dense(
            query_vector, candidates, vectors, top_k=len(candidates)
        )
        return evaluate_hybrid.fuse(lexical, dense)
