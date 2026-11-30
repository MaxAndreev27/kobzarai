FROM ghcr.io/astral-sh/uv:0.13.10 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY backend/pyproject.toml backend/uv.lock ./backend/
RUN uv sync --project backend --frozen --no-dev --no-install-project
COPY backend/__init__.py backend/main.py backend/hybrid.py ./backend/
COPY backend/data/poems-uk-audited-v1.jsonl ./backend/data/
COPY ml/evaluation/retrieval.py ml/evaluation/compare_retrieval.py ml/evaluation/evaluate_hybrid.py ./ml/evaluation/

USER 65532:65532
CMD ["/app/backend/.venv/bin/uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
