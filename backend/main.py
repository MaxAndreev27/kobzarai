"""Experimental single-turn API."""

import hashlib
import logging
import os
import re
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.embedding_index import DEFAULT_INDEX_PATH, load_embedding_index
from backend.hybrid import HybridSearch
from ml.evaluation import retrieval

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = Path(
    os.environ.get("KOBZAR_CORPUS", ROOT / "backend/data/poems-uk-audited-v1.jsonl")
)
EMBEDDING_INDEX_PATH = Path(
    os.environ.get("KOBZAR_EMBEDDING_INDEX", DEFAULT_INDEX_PATH)
)
MODEL = "qwen3.5:9b"
OLLAMA_CHAT = "http://127.0.0.1:11434/api/chat"
RUNPOD_MODEL = "qwen/qwen3.5-9b"
RUNPOD_WAIT_SECONDS = 360
OPTIONS = {
    "num_ctx": 4096,
    "num_predict": 160,
    "temperature": 0.2,
    "top_p": 0.8,
    "top_k": 20,
    "seed": 42,
}
SYSTEM_PROMPT = (
    "Ти — ШІ-співрозмовник, натхненний Тарасом Шевченком, а не історична "
    "особа. Відповідай українською максимум двома короткими реченнями й "
    "лише за наведеними джерелами. Якщо питають «про що твір», скажи, що "
    "робить або просить ліричний герой, а не переказуй загальні теми. Додай "
    "коротку дослівну цитату, яка безпосередньо підтверджує відповідь. Не "
    "додавай біографічних дат, жанрових тверджень чи фактів, відсутніх у "
    "фрагментах. Якщо фрагменти не відповідають, скажи про нестачу даних. "
    "Не вигадуй цитат і не роби висновків про відсутність фактів в усьому "
    "творі або корпусі."
)
UNGROUNDED_SYSTEM_PROMPT = (
    "Ти — ШІ-співрозмовник, натхненний Тарасом Шевченком, а не історична "
    "особа. Не називай себе людиною чи Шевченком і не приписуй собі "
    "людських почуттів або досвіду. Відповідай українською максимум двома "
    "короткими реченнями, до 45 слів. Джерел до цього запитання не знайдено: "
    "не вигадуй цитат, частоти вживання, причин чи особистих поглядів "
    "Шевченка. Якщо питають про частоту або причину вживання слова автором, "
    "не стверджуй їх без джерел: скажи, що без назви твору це неможливо "
    "перевірити, і попроси назвати твір. За потреби зазнач, що слово сьогодні "
    "може сприйматися як образливе, не приписуючи цього авторові. Не "
    "узагальнюй щодо груп людей. Якщо не знаєш відповіді, чесно скажи про це."
)
REFUSALS = {
    "no_quote": "Наведіть одну цитату в лапках.",
    "multiple_quotes": "Наведіть одну цитату за раз.",
    "quote_too_short": "Наведіть цитату щонайменше з чотирьох слів.",
    "not_found": "Не вдалося знайти текст у доступному корпусі; це не доводить, що він не існує.",
    "ambiguous": "Не вдалося однозначно визначити запис. Уточніть запит.",
    "no_relevant_chunk": "Не вдалося знайти відповідний фрагмент у доступному корпусі.",
}
logger = logging.getLogger(__name__)
ALL_OCCURRENCES_REQUEST = re.compile(
    r"\b(?:знайди|покажи|виведи|переліч)\b.*"
    r"\b(?:всі|усі)\s+(?:місц\w*|випадк\w*|згадк\w*)\b.*\bслово\b",
    re.IGNORECASE | re.DOTALL,
)
WORD_AFTER_LABEL = re.compile(r"\bслово\s+([^\W_]+)", re.IGNORECASE)
WORD_DEFINITION_QUERY = re.compile(
    r"\b(?:що\s+таке|що\s+означає|що\s+значить|значенн\w*|"
    r"визначенн\w*|поясни(?:ти)?\s+слово)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GenerationConfig:
    provider: Literal["ollama", "runpod"]
    model: str
    endpoint_id: str = ""
    api_key: str = field(default="", repr=False)


class ApiSecurity:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.attempts: deque[float] = deque()
        self.lock = threading.Lock()

    def check_generation_limit(self) -> None:
        with self.lock:
            now = time.monotonic()
            while self.attempts and self.attempts[0] <= now - 60:
                self.attempts.popleft()
            if len(self.attempts) >= 5:
                retry_after = max(1, int(self.attempts[0] + 60 - now) + 1)
                raise HTTPException(
                    status_code=429,
                    detail="Generation rate limit exceeded",
                    headers={"Retry-After": str(retry_after)},
                )
            self.attempts.append(now)


def api_security_config() -> ApiSecurity | None:
    mode = os.environ.get("KOBZAR_API_AUTH", "disabled")
    if mode == "disabled":
        return None
    if mode != "required":
        raise ValueError("KOBZAR_API_AUTH must be disabled or required")
    api_key = os.environ.get("KOBZAR_API_KEY", "")
    if not re.fullmatch(r"[0-9a-f]{64}", api_key):
        raise ValueError("KOBZAR_API_KEY must be 64 lowercase hexadecimal characters")
    return ApiSecurity(api_key)


def generation_config() -> GenerationConfig:
    provider = os.environ.get("KOBZAR_GENERATION_PROVIDER", "ollama")
    if provider == "ollama":
        return GenerationConfig(provider="ollama", model=MODEL)
    if provider != "runpod":
        raise ValueError("KOBZAR_GENERATION_PROVIDER must be ollama or runpod")
    endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID", "")
    api_key = os.environ.get("RUNPOD_API_KEY", "")
    model = os.environ.get("RUNPOD_MODEL", RUNPOD_MODEL)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", endpoint_id):
        raise ValueError("RUNPOD_ENDPOINT_ID must contain only letters, digits, - or _")
    if not api_key or api_key != api_key.strip() or any(c.isspace() for c in api_key):
        raise ValueError("RUNPOD_API_KEY must be set without whitespace")
    if not model or model != model.strip():
        raise ValueError("RUNPOD_MODEL must be a non-empty model name")
    return GenerationConfig(
        provider="runpod", model=model, endpoint_id=endpoint_id, api_key=api_key
    )


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["title", "quote", "auto"]
    retrieval_method: Literal["lexical", "hybrid"] = "lexical"
    answer_mode: Literal["generated", "sources"] = "generated"
    allow_ungrounded: bool = False

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank")
        return value

    @model_validator(mode="after")
    def hybrid_requires_title(self) -> "ChatRequest":
        if self.mode == "quote" and self.retrieval_method != "lexical":
            raise ValueError("Hybrid retrieval is only available in title mode")
        return self


class Source(BaseModel):
    id: int
    title: str
    url: str
    start_char: int
    end_char: int
    text: str


class ChatResponse(BaseModel):
    experimental: Literal[True] = True
    status: Literal["generated", "ungrounded", "sources", "refused"]
    retrieval_status: str
    retrieval_method: Literal["lexical", "hybrid"]
    answer: str
    sources: list[Source]
    model: str | None
    corpus_sha256: str


def should_generate_ungrounded(body: ChatRequest) -> bool:
    if not body.allow_ungrounded or body.mode == "quote":
        return False

    quotations = list(retrieval.QUOTE_RE.finditer(body.question))
    if not quotations:
        return True

    if len(quotations) == 1:
        quoted_text = next(
            group for group in quotations[0].groups() if group is not None
        )
        return (
            len(retrieval.QUOTE_WORD_RE.findall(quoted_text)) == 1
            and WORD_DEFINITION_QUERY.search(body.question) is not None
        )

    return False


def find_word_occurrences(
    question: str, corpus: list[retrieval.Work]
) -> tuple[str, int, list[Source]] | None:
    if not ALL_OCCURRENCES_REQUEST.search(question):
        return None

    quotations = list(retrieval.QUOTE_RE.finditer(question))
    if quotations:
        if len(quotations) != 1:
            return None
        raw_term = next(
            group for group in quotations[0].groups() if group is not None
        ).strip()
    else:
        term_match = WORD_AFTER_LABEL.search(question)
        if term_match is None:
            return None
        raw_term = term_match.group(1)
    terms = retrieval.QUOTE_WORD_RE.findall(raw_term)
    if len(terms) != 1 or terms[0].casefold() != raw_term.casefold():
        return None
    term = terms[0].casefold()

    occurrence_count = 0
    places: dict[tuple[int, int, int], Source] = {}
    for work in corpus:
        text = work["text"]
        for match in retrieval.TOKEN_RE.finditer(text):
            if not match.group().casefold().startswith(term):
                continue
            occurrence_count += 1
            start_char = text.rfind("\n", 0, match.start()) + 1
            end_char = text.find("\n", match.end())
            if end_char == -1:
                end_char = len(text)
            key = (work["id"], start_char, end_char)
            places.setdefault(
                key,
                Source(
                    id=work["id"],
                    title=work["title"],
                    url=work["source"],
                    start_char=start_char,
                    end_char=end_char,
                    text=text[start_char:end_char].strip(),
                ),
            )
    return term, occurrence_count, list(places.values())


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.api_security = api_security_config()
    app.state.generation = generation_config()
    data = CORPUS_PATH.read_bytes()
    app.state.corpus = retrieval.load_corpus(data)
    app.state.chunks = retrieval.build_chunks(app.state.corpus)
    app.state.corpus_sha256 = hashlib.sha256(data).hexdigest()
    index = load_embedding_index(
        EMBEDDING_INDEX_PATH,
        expected_corpus_sha256=app.state.corpus_sha256,
        expected_chunks=app.state.chunks,
    )
    app.state.hybrid_search = HybridSearch(index)
    yield


app = FastAPI(title="KobzarAI experimental API", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def require_api_key(request: Request, call_next):
    security: ApiSecurity | None = request.app.state.api_security
    if security is not None:
        key = request.headers.get("X-Kobzar-API-Key", "")
        if not re.fullmatch(r"[0-9a-f]{64}", key) or not secrets.compare_digest(
            security.api_key, key
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized"},
                headers={"WWW-Authenticate": "APIKey"},
            )
    return await call_next(request)


def find_sources(
    question: str,
    mode: Literal["title", "quote"],
    corpus: list[retrieval.Work],
    chunks: list[retrieval.Chunk],
    retrieval_method: Literal["lexical", "hybrid"] = "lexical",
    hybrid_search: HybridSearch | None = None,
) -> tuple[str, list[retrieval.SearchHit]]:
    if mode == "quote":
        return retrieval.search_quote(question, corpus, chunks)
    status, work = retrieval.find_work(question, corpus)
    if work is None:
        return status, []
    if retrieval_method == "hybrid":
        if hybrid_search is None:
            raise ValueError("Hybrid retrieval is not initialized")
        try:
            hits = hybrid_search.search(question, work, chunks)
        except requests.Timeout as exc:
            logger.warning("Hybrid retrieval timed out: %s", exc)
            raise HTTPException(
                status_code=504, detail="Hybrid retrieval timed out"
            ) from exc
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            logger.warning("Hybrid retrieval failed: %s", exc)
            raise HTTPException(
                status_code=502, detail="Hybrid retrieval failed"
            ) from exc
    else:
        hits = retrieval.search_chunks(
            question, chunks, work_id=work["id"], exclude_title=work["title"]
        )
    return ("matched", hits) if hits else ("no_relevant_chunk", [])


def generate_answer(
    question: str,
    mode: Literal["title", "quote"],
    hits: list[retrieval.SearchHit],
    config: GenerationConfig,
) -> tuple[str, str]:
    prompt = retrieval.add_chunk_context(question, hits) if hits else question
    if hits and mode == "quote":
        prompt += f"\n\nНазва знайденого твору: «{hits[0]['chunk']['title']}»."
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT if hits else UNGROUNDED_SYSTEM_PROMPT,
        },
        {"role": "user", "content": prompt},
    ]
    if config.provider == "runpod":
        return generate_runpod(messages, config)
    payload = {
        "model": config.model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": OPTIONS,
    }
    try:
        response = requests.post(OLLAMA_CHAT, json=payload, timeout=(10, 300))
        response.raise_for_status()
        result = response.json()
    except requests.Timeout as exc:
        logger.warning("Ollama request timed out")
        raise HTTPException(status_code=504, detail="Ollama request timed out") from exc
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Ollama request failed: %s", exc)
        raise HTTPException(status_code=502, detail="Ollama request failed") from exc
    if (
        not isinstance(result, dict)
        or result.get("done") is not True
        or result.get("done_reason") != "stop"
        or not isinstance(result.get("message"), dict)
        or not isinstance(result["message"].get("content"), str)
        or not result["message"]["content"].strip()
        or type(result.get("prompt_eval_count")) is not int
        or not 0
        < result["prompt_eval_count"]
        < OPTIONS["num_ctx"] - OPTIONS["num_predict"]
    ):
        logger.warning("Ollama returned an incomplete or invalid response")
        raise HTTPException(
            status_code=502, detail="Ollama returned an incomplete or invalid response"
        )
    return result["message"]["content"], config.model


def generate_runpod(
    messages: list[dict[str, str]], config: GenerationConfig
) -> tuple[str, str]:
    base_url = f"https://api.runpod.ai/v2/{config.endpoint_id}"
    headers = {"Authorization": f"Bearer {config.api_key}"}
    payload = {
        "input": {
            "route": "/v1/chat/completions",
            "body": {
                "model": config.model,
                "messages": messages,
                "stream": False,
                "max_tokens": OPTIONS["num_predict"],
                "temperature": OPTIONS["temperature"],
                "top_p": OPTIONS["top_p"],
                "top_k": OPTIONS["top_k"],
                "seed": OPTIONS["seed"],
                "chat_template_kwargs": {"enable_thinking": False},
            },
        },
        "policy": {"ttl": RUNPOD_WAIT_SECONDS * 1000, "executionTimeout": 300000},
    }
    deadline = time.monotonic() + RUNPOD_WAIT_SECONDS
    try:
        response = requests.post(
            f"{base_url}/run",
            headers=headers,
            json=payload,
            timeout=(10, 30),
            allow_redirects=False,
        )
        response.raise_for_status()
        if not 200 <= response.status_code < 300:
            raise ValueError("Unexpected Runpod HTTP status")
        job = response.json()
        if (
            not isinstance(job, dict)
            or not isinstance(job.get("id"), str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", job["id"])
        ):
            raise ValueError("Invalid Runpod job ID")
        interval = 1
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise requests.Timeout()
            response = requests.get(
                f"{base_url}/status/{job['id']}",
                headers=headers,
                timeout=(min(10, remaining / 2), min(30, remaining / 2)),
                allow_redirects=False,
            )
            response.raise_for_status()
            if not 200 <= response.status_code < 300:
                raise ValueError("Unexpected Runpod HTTP status")
            job_status = response.json()
            if not isinstance(job_status, dict):
                raise TypeError("Invalid Runpod job status")
            status = job_status.get("status")
            if status == "COMPLETED":
                break
            if status == "TIMED_OUT":
                raise requests.Timeout()
            if status not in ("IN_QUEUE", "IN_PROGRESS"):
                raise ValueError("Runpod job failed or returned an invalid status")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise requests.Timeout()
            time.sleep(min(interval, remaining))
            interval = min(interval * 2, 10)
        output = job_status.get("output")
        if (
            not isinstance(output, list)
            or len(output) != 1
            or not isinstance(output[0], dict)
        ):
            raise ValueError("Invalid Runpod output")
        result = output[0]
        choices = result.get("choices")
        usage = result.get("usage")
        model = result.get("model")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
            or choices[0].get("finish_reason") != "stop"
            or not isinstance(choices[0].get("message"), dict)
            or not isinstance(choices[0]["message"].get("content"), str)
            or not isinstance(usage, dict)
            or type(usage.get("prompt_tokens")) is not int
            or not 0
            < usage["prompt_tokens"]
            < OPTIONS["num_ctx"] - OPTIONS["num_predict"]
            or not isinstance(model, str)
            or not model.strip()
        ):
            raise ValueError("Incomplete or invalid Runpod response")
        content = re.sub(
            r"^\s*<think>\s*</think>\s*", "", choices[0]["message"]["content"]
        ).strip()
        if not content or "<think>" in content or "</think>" in content:
            raise ValueError("Invalid Runpod response content")
        return content, model
    except requests.Timeout as exc:
        logger.warning("Runpod request timed out; a submitted job may still run")
        raise HTTPException(status_code=504, detail="Runpod request timed out") from exc
    except (requests.RequestException, ValueError, TypeError) as exc:
        logger.warning("Runpod request failed or returned an invalid response")
        raise HTTPException(status_code=502, detail="Runpod request failed") from exc


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    if body.mode == "auto":
        occurrence_result = find_word_occurrences(
            body.question, request.app.state.corpus
        )
        if occurrence_result is not None:
            term, count, sources = occurrence_result
            answer = (
                f"Збігів з основою «{term}» у корпусі: {count}; "
                f"рядків з такими збігами: {len(sources)}. "
                "Нижче наведено місця з текстів; "
                "сюди можуть входити словоформи й похідні слова."
                if count
                else f"У доступному корпусі не знайдено слова з основою «{term}»."
            )
            return ChatResponse(
                status="sources",
                retrieval_status="term_matches" if count else "term_not_found",
                retrieval_method="lexical",
                answer=answer,
                sources=sources,
                model=None,
                corpus_sha256=request.app.state.corpus_sha256,
            )

    mode: Literal["title", "quote"] = "title" if body.mode == "auto" else body.mode
    method = body.retrieval_method
    if body.mode == "auto":
        quote_status, quote_hits = retrieval.search_quote(
            body.question, request.app.state.corpus, request.app.state.chunks
        )
        if quote_hits or quote_status == "ambiguous":
            mode = "quote"
            method = "lexical"
            status, hits = quote_status, quote_hits
        else:
            status, hits = find_sources(
                body.question,
                mode,
                request.app.state.corpus,
                request.app.state.chunks,
                method,
                request.app.state.hybrid_search,
            )
    else:
        status, hits = find_sources(
            body.question,
            mode,
            request.app.state.corpus,
            request.app.state.chunks,
            method,
            request.app.state.hybrid_search,
        )
    if not hits:
        if body.answer_mode == "generated" and should_generate_ungrounded(body):
            if request.app.state.api_security is not None:
                request.app.state.api_security.check_generation_limit()
            answer, model = generate_answer(
                body.question, mode, hits, request.app.state.generation
            )
            return ChatResponse(
                status="ungrounded",
                retrieval_status=status,
                retrieval_method=method,
                answer=answer,
                sources=[],
                model=model,
                corpus_sha256=request.app.state.corpus_sha256,
            )
        return ChatResponse(
            status="refused",
            retrieval_status=status,
            retrieval_method=method,
            answer=REFUSALS[status],
            sources=[],
            model=None,
            corpus_sha256=request.app.state.corpus_sha256,
        )
    sources = [
        Source(
            id=hit["chunk"]["id"],
            title=hit["chunk"]["title"],
            url=hit["chunk"]["source"],
            start_char=hit["chunk"]["start_char"],
            end_char=hit["chunk"]["end_char"],
            text=hit["chunk"]["text"],
        )
        for hit in hits
    ]
    if body.answer_mode == "generated":
        if request.app.state.api_security is not None:
            request.app.state.api_security.check_generation_limit()
        answer, model = generate_answer(
            body.question, mode, hits, request.app.state.generation
        )
    else:
        answer = (
            "Знайдені фрагменти можуть не містити відповіді; перевірте їх самостійно."
        )
        model = None
    return ChatResponse(
        status=body.answer_mode,
        retrieval_status=status,
        retrieval_method=method,
        answer=answer,
        sources=sources,
        model=model,
        corpus_sha256=request.app.state.corpus_sha256,
    )
