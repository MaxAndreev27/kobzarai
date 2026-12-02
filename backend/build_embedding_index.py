"""Build a static BGE-M3 index from the bundled poetry corpus."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

from backend.embedding_index import API, MODEL, get_model_digest, write_embedding_index
from ml.evaluation import compare_retrieval as comparison
from ml.evaluation import retrieval

CORPUS_PATH = Path(__file__).with_name("data") / "poems-uk-audited-v1.jsonl"
DEFAULT_OUTPUT = Path(__file__).with_name("data") / "bge-m3-index.json.gz"


def embed(texts: list[str]) -> list[list[float]]:
    response = requests.post(
        f"{API}/embed",
        json={
            "model": MODEL,
            "input": texts,
            "truncate": False,
            "keep_alive": "10m",
            "options": comparison.OPTIONS,
        },
        timeout=(10, 300),
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("embeddings"), list):
        raise TypeError("Invalid Ollama embeddings response")
    raw_vectors = payload["embeddings"]
    if len(raw_vectors) != len(texts):
        raise ValueError("Unexpected number of embeddings")
    return [comparison.normalize_vector(vector) for vector in raw_vectors]


def build_index(
    corpus_path: Path, output_path: Path, *, overwrite: bool = False
) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Embedding index already exists: {output_path}")
    corpus_data = corpus_path.read_bytes()
    corpus = retrieval.load_corpus(corpus_data)
    chunks = retrieval.build_chunks(corpus)
    model_digest = get_model_digest()
    started = time.monotonic()
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), comparison.BATCH_SIZE):
        batch = chunks[start : start + comparison.BATCH_SIZE]
        vectors.extend(embed([chunk["text"] for chunk in batch]))
        print(f"Embedded {len(vectors)}/{len(chunks)} chunks", flush=True)
    if get_model_digest() != model_digest:
        raise ValueError("Embedding model changed during index build")
    dimensions = write_embedding_index(
        output_path,
        model_name=MODEL,
        model_digest=model_digest,
        corpus_sha256=hashlib.sha256(corpus_data).hexdigest(),
        chunks=chunks,
        vectors=vectors,
        overwrite=overwrite,
    )
    print(
        json.dumps(
            {
                "model": MODEL,
                "model_digest": model_digest,
                "works": len(corpus),
                "chunks": len(chunks),
                "dimensions": dimensions,
                "elapsed_seconds": round(time.monotonic() - started, 1),
                "output": str(output_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    build_index(args.corpus, args.output, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
