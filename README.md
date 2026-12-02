# KobzarAI

KobzarAI is an experimental, local Ukrainian-language AI companion inspired
by the works of Taras Shevchenko. It combines source retrieval with a language
model (local Ollama by default, or Runpod) and a minimal FastAPI backend. The assistant is an AI character,
not the historical person.

The project is a research prototype, **not production-ready**. Retrieved
passages may be irrelevant or misattributed, and the model can invent facts
even when sources are provided. Responses require human verification. Local API
authentication is disabled by default; do not expose that configuration to an
untrusted network. See the [Fly.io setup](backend/README.md#flyio-і-github-actions)
for the password-protected test deployment and its limitations.

## Repository

- [`ml/`](ml/) — corpus preparation, retrieval experiments, evaluation, and tests.
- [`backend/`](backend/) — experimental single-turn local FastAPI service.
- [`frontend/`](frontend/) — local Vue interface for the experimental API.

The API currently supports explicit title-based lexical search and exact
normalized quote search. Hybrid retrieval is opt-in for title search;
confidence thresholds are not used by the API.
The Vue interface selects exact-quote or hybrid title-based retrieval
automatically. Hybrid retrieval requires the Ollama `bge-m3` embedding model.
The bundled BGE-M3 vectors are precomputed in
[`backend/data/bge-m3-index.json.gz`](backend/data/bge-m3-index.json.gz), so
hybrid requests embed only the user's query.
Without an identified source, it opts into general model answers marked as
unsupported by the corpus; it does not search the whole corpus by meaning.

## Getting started

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and a local
running [Ollama](https://ollama.com/) with `qwen3:8b` by default and `bge-m3`
for hybrid retrieval, or an explicitly configured Runpod generation endpoint.
See the
[backend guide](backend/README.md) for corpus setup, startup, an API example,
and known limitations.

If the corpus or embedding model changes, regenerate the static vectors while
Ollama is running with `bge-m3`:

```sh
uv run --project backend python -m backend.build_embedding_index --overwrite
```

For the local Vue interface, see the [frontend guide](frontend/README.md).

The audited runtime corpus and precomputed BGE-M3 index are included in
[`backend/data/`](backend/data/). Other local corpora, downloaded models, and
experiment outputs are not committed.
To rebuild the corpus from the configured source, run these commands from the
repository root after checking the source's terms:

```sh
uv sync --project ml
PYTHONPATH=ml/src uv run --project ml python -m kobzarai.scrape
PYTHONPATH=ml/src uv run --project ml python -m kobzarai.filter
```

These commands use the network when source pages are not cached and overwrite
the corresponding processed corpus files. The [ML guide](ml/evaluation/README.md)
describes creating a separate quarantined copy for review and the retrieval
experiments. Check model and data licenses before downloading or redistributing
their content.

## Evaluation and contributing

The development results are limited and are not an independent human-reviewed
benchmark. See the [evaluation guide](ml/evaluation/README.md) and
[human review worksheet](ml/evaluation/HUMAN_REVIEW.md). Contributions are
welcome; please read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).

## License

Project code and documentation are available under the [MIT License](LICENSE).
Third-party texts, models, and datasets are subject to their own terms.
