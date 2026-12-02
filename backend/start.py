"""Start Ollama locally before serving the API."""

import logging
import signal
import subprocess
import time
from types import FrameType

import requests

OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
EMBEDDING_MODEL = "bge-m3:latest"
STARTUP_TIMEOUT_SECONDS = 60

logger = logging.getLogger(__name__)


def wait_for_embedding_model(process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Ollama exited before becoming ready")
        try:
            response = requests.get(OLLAMA_TAGS_URL, timeout=1)
            response.raise_for_status()
            payload = response.json()
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(1)
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            raise TypeError("Ollama returned an invalid model list")
        if not any(
            isinstance(model, dict) and model.get("name") == EMBEDDING_MODEL
            for model in payload["models"]
        ):
            raise RuntimeError(f"Required Ollama model is missing: {EMBEDDING_MODEL}")
        return
    raise TimeoutError("Ollama did not become ready in time")


def stop_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        try:
            process.terminate()
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main() -> int:
    ollama = subprocess.Popen(["ollama", "serve"])
    backend: subprocess.Popen[bytes] | None = None
    try:
        wait_for_embedding_model(ollama)
        backend = subprocess.Popen(
            [
                "/app/backend/.venv/bin/uvicorn",
                "backend.main:app",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
            ]
        )
        while backend.poll() is None:
            if ollama.poll() is not None:
                logger.error("Ollama exited while the API was running")
                return 1
            time.sleep(0.2)
        return backend.wait()
    finally:
        if backend is not None:
            stop_process(backend)
        stop_process(ollama)


def exit_on_signal(signum: int, _frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    signal.signal(signal.SIGTERM, exit_on_signal)
    signal.signal(signal.SIGINT, exit_on_signal)
    raise SystemExit(main())
