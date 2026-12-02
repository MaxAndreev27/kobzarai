"""Load and validate precomputed chunk embeddings."""

import gzip
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import requests

from ml.evaluation import compare_retrieval as comparison
from ml.evaluation import retrieval

API = "http://127.0.0.1:11434/api"
MODEL = comparison.MODEL
FORMAT_VERSION = 1
DEFAULT_INDEX_PATH = Path(__file__).with_name("data") / "bge-m3-index.json.gz"
ChunkKey: TypeAlias = tuple[int, int, int]


@dataclass(frozen=True)
class EmbeddingIndex:
    model: str
    model_digest: str
    corpus_sha256: str
    dimensions: int
    vectors: dict[ChunkKey, list[float]]


def chunk_key(chunk: retrieval.Chunk) -> ChunkKey:
    return (chunk["id"], chunk["start_char"], chunk["end_char"])


def get_model_digest(model_name: str = MODEL) -> str:
    response = requests.get(f"{API}/tags", timeout=10)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise TypeError("Invalid Ollama model list")
    models = payload["models"]
    if any(
        not isinstance(item, dict) or not isinstance(item.get("name"), str)
        for item in models
    ):
        raise ValueError("Invalid Ollama model entry")
    model = next((item for item in models if item["name"] == model_name), None)
    if model is None or not isinstance(model.get("digest"), str) or not model["digest"]:
        raise ValueError(f"Local embedding model unavailable: {model_name}")
    return model["digest"]


def load_embedding_index(
    path: Path,
    *,
    expected_corpus_sha256: str,
    expected_chunks: list[retrieval.Chunk],
    model_name: str = MODEL,
) -> EmbeddingIndex:
    with gzip.open(path, "rt", encoding="utf-8") as index_file:
        payload = json.load(index_file)
    if not isinstance(payload, dict):
        raise TypeError("Invalid embedding index")
    format_version = payload.get("format_version")
    if (
        not isinstance(format_version, int)
        or isinstance(format_version, bool)
        or format_version != FORMAT_VERSION
    ):
        raise ValueError("Unsupported embedding index format")
    model_digest = payload.get("model_digest")
    corpus_sha256 = payload.get("corpus_sha256")
    dimensions = payload.get("dimensions")
    records = payload.get("vectors")
    if payload.get("model") != model_name:
        raise ValueError(f"Embedding index model does not match {model_name}")
    if not isinstance(model_digest, str) or not model_digest:
        raise ValueError("Invalid embedding model digest")
    if corpus_sha256 != expected_corpus_sha256:
        raise ValueError("Embedding index corpus does not match the loaded corpus")
    if (
        not isinstance(dimensions, int)
        or isinstance(dimensions, bool)
        or dimensions < 1
    ):
        raise ValueError("Invalid embedding dimensions")
    if not isinstance(records, list) or len(records) != len(expected_chunks):
        raise ValueError("Embedding index chunk count does not match the corpus")

    expected_keys = {chunk_key(chunk) for chunk in expected_chunks}
    vectors: dict[ChunkKey, list[float]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Invalid embedding index record")
        key_values = (
            record.get("id"),
            record.get("start_char"),
            record.get("end_char"),
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in key_values
        ):
            raise ValueError("Invalid embedding index chunk key")
        key: ChunkKey = key_values
        if key not in expected_keys or key in vectors:
            raise ValueError("Unexpected or duplicate chunk in embedding index")
        vector = record.get("vector")
        if (
            not isinstance(vector, list)
            or len(vector) != dimensions
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in vector
            )
        ):
            raise ValueError("Invalid embedding vector")
        vectors[key] = comparison.normalize_vector(vector)
    if vectors.keys() != expected_keys:
        raise ValueError("Embedding index is missing corpus chunks")
    return EmbeddingIndex(
        model=model_name,
        model_digest=model_digest,
        corpus_sha256=corpus_sha256,
        dimensions=dimensions,
        vectors=vectors,
    )


def write_embedding_index(
    path: Path,
    *,
    model_name: str,
    model_digest: str,
    corpus_sha256: str,
    chunks: list[retrieval.Chunk],
    vectors: list[list[float]],
    overwrite: bool = False,
) -> int:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Embedding index already exists: {path}")
    if not model_name or not model_digest or not corpus_sha256:
        raise ValueError("Model, model digest, and corpus hash must not be empty")
    if len(chunks) != len(vectors) or not vectors:
        raise ValueError("Chunk and embedding counts differ or are empty")
    normalized = [comparison.normalize_vector(vector) for vector in vectors]
    dimensions = len(normalized[0])
    if any(len(vector) != dimensions for vector in normalized):
        raise ValueError("Inconsistent embedding dimensions")
    keys = [chunk_key(chunk) for chunk in chunks]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate chunk in embedding index")

    payload = {
        "format_version": FORMAT_VERSION,
        "model": model_name,
        "model_digest": model_digest,
        "corpus_sha256": corpus_sha256,
        "dimensions": dimensions,
        "vectors": [
            {
                "id": chunk["id"],
                "start_char": chunk["start_char"],
                "end_char": chunk["end_char"],
                "vector": vector,
            }
            for chunk, vector in zip(chunks, normalized, strict=True)
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        with gzip.open(temporary_path, "wt", encoding="utf-8") as index_file:
            json.dump(
                payload,
                index_file,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        os.chmod(temporary_path, 0o644)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return dimensions
