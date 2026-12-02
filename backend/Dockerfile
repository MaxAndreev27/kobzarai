FROM ghcr.io/astral-sh/uv:0.13.10 AS uv
FROM ollama/ollama:0.40.19 AS ollama-model

ENV OLLAMA_HOST=127.0.0.1:11434
ENV OLLAMA_MODELS=/opt/ollama/models

RUN set -eu; \
    mkdir -p "$OLLAMA_MODELS" /opt/ollama-runtime; \
    ollama serve >/tmp/ollama.log 2>&1 & \
    server_pid=$!; \
    attempt=0; \
    until ollama list >/dev/null 2>&1; do \
        if ! kill -0 "$server_pid" 2>/dev/null; then \
            cat /tmp/ollama.log; \
            exit 1; \
        fi; \
        attempt=$((attempt + 1)); \
        if [ "$attempt" -ge 60 ]; then \
            cat /tmp/ollama.log; \
            exit 1; \
        fi; \
        sleep 1; \
    done; \
    ollama pull bge-m3:latest; \
    cp -a /usr/lib/ollama/lib*.so* /usr/lib/ollama/llama-server \
        /usr/lib/ollama/llama-quantize /opt/ollama-runtime/; \
    kill "$server_pid"; \
    wait "$server_pid" || true

FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libopenblas0 libvulkan1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
COPY --from=ollama-model /usr/bin/ollama /usr/local/bin/ollama
COPY --from=ollama-model /opt/ollama-runtime /usr/local/lib/ollama
COPY --from=ollama-model --chown=65532:65532 /opt/ollama/models /opt/ollama/models

ENV HOME=/home/app
ENV LD_LIBRARY_PATH=/usr/local/lib/ollama
ENV OLLAMA_HOST=127.0.0.1:11434
ENV OLLAMA_LLM_LIBRARY=cpu
ENV OLLAMA_MODELS=/opt/ollama/models
ENV OLLAMA_VULKAN=false

RUN mkdir -p /home/app && chown 65532:65532 /home/app

WORKDIR /app
COPY backend/pyproject.toml backend/uv.lock ./backend/
RUN uv sync --project backend --frozen --no-dev --no-install-project
COPY backend/__init__.py backend/main.py backend/hybrid.py \
    backend/embedding_index.py ./backend/
COPY backend/start.py ./backend/
COPY backend/data/poems-uk-audited-v1.jsonl \
    backend/data/bge-m3-index.json.gz ./backend/data/
COPY ml/evaluation/retrieval.py ml/evaluation/compare_retrieval.py ml/evaluation/evaluate_hybrid.py ./ml/evaluation/

USER 65532:65532
CMD ["/app/backend/.venv/bin/python", "-m", "backend.start"]
