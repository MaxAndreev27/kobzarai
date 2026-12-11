import hashlib
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from fastapi.testclient import TestClient

from backend import main
from backend.embedding_index import MODEL, EmbeddingIndex, chunk_key


class BundledCorpusTests(unittest.TestCase):
    def test_bundled_corpus_loads_and_excludes_quarantined_record(self):
        corpus = main.ROOT / "backend/data/poems-uk-audited-v1.jsonl"
        with (
            patch.object(main, "CORPUS_PATH", corpus),
            patch.dict(
                os.environ,
                {"KOBZAR_GENERATION_PROVIDER": "ollama", "KOBZAR_API_AUTH": "disabled"},
            ),
            TestClient(main.app) as client,
        ):
            self.assertTrue(client.app.state.corpus)
            self.assertNotIn(3984, {work["id"] for work in client.app.state.corpus})


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        corpus = Path(self.directory.name) / "corpus.jsonl"
        records = [
            {
                "id": 1,
                "title": "Розрита могила",
                "source": "https://example.org/1",
                "text": "Дніпро, брат мій, висихає, мене покидає.",
            },
            {
                "id": 2,
                "title": "Інший твір",
                "source": "https://example.org/2",
                "text": "Цей рядок існує у двох записах.",
            },
            {
                "id": 3,
                "title": "Третій твір",
                "source": "https://example.org/3",
                "text": "Цей рядок існує у двох записах.",
            },
        ]
        data = "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in records
        )
        corpus.write_text(data, encoding="utf-8")
        self.sha256 = hashlib.sha256(data.encode()).hexdigest()
        chunks = main.retrieval.build_chunks(records)
        index = EmbeddingIndex(
            model=MODEL,
            model_digest="test-model-digest",
            corpus_sha256=self.sha256,
            dimensions=2,
            vectors={chunk_key(chunk): [1.0, 0.0] for chunk in chunks},
        )
        index_patcher = patch.object(main, "load_embedding_index", return_value=index)
        index_patcher.start()
        self.addCleanup(index_patcher.stop)
        self.patcher = patch.object(main, "CORPUS_PATH", corpus)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        env_patcher = patch.dict(
            os.environ,
            {"KOBZAR_GENERATION_PROVIDER": "ollama", "KOBZAR_API_AUTH": "disabled"},
        )
        env_patcher.start()
        self.addCleanup(env_patcher.stop)

    def test_api_security_requires_valid_configuration(self):
        for variables in (
            {"KOBZAR_API_AUTH": "unexpected"},
            {"KOBZAR_API_AUTH": "required", "KOBZAR_API_KEY": ""},
            {"KOBZAR_API_AUTH": "required", "KOBZAR_API_KEY": "not-a-key"},
        ):
            with (
                self.subTest(variables=variables),
                patch.dict(os.environ, variables),
                self.assertRaises(ValueError),
                TestClient(main.app),
            ):
                pass

    def test_api_key_protects_all_routes_without_exposing_key(self):
        key = "a" * 64
        with (
            patch.dict(
                os.environ, {"KOBZAR_API_AUTH": "required", "KOBZAR_API_KEY": key}
            ),
            TestClient(main.app) as client,
            patch.object(main.requests, "post") as post,
        ):
            for headers in ({}, {"X-Kobzar-API-Key": "b" * 64}):
                response = client.post(
                    "/chat",
                    headers=headers,
                    json={
                        "mode": "auto",
                        "question": "Як справи?",
                        "allow_ungrounded": True,
                    },
                )
                self.assertEqual(response.status_code, 401)
                self.assertNotIn(key, response.text)
            self.assertEqual(client.get("/docs").status_code, 401)
            post.assert_not_called()
            self.assertEqual(
                client.get(
                    "/openapi.json", headers={"X-Kobzar-API-Key": key}
                ).status_code,
                200,
            )

    def test_generation_rate_limit_does_not_count_refusals_or_source_requests(self):
        key = "a" * 64
        headers = {"X-Kobzar-API-Key": key}
        body = {"mode": "auto", "question": "Як справи?", "allow_ungrounded": True}
        with (
            patch.dict(
                os.environ, {"KOBZAR_API_AUTH": "required", "KOBZAR_API_KEY": key}
            ),
            TestClient(main.app) as client,
            patch.object(
                main.requests, "post", return_value=self.model_response()
            ) as post,
        ):
            grounded = {
                "mode": "title",
                "question": "Хто називає Дніпро братом у «Розритій могилі»?",
            }
            self.assertEqual(
                client.post("/chat", headers=headers, json=grounded).status_code, 200
            )
            for _ in range(4):
                self.assertEqual(
                    client.post("/chat", headers=headers, json=body).status_code, 200
                )
            limited = client.post("/chat", headers=headers, json=body)
            self.assertEqual(limited.status_code, 429)
            self.assertGreater(int(limited.headers["Retry-After"]), 0)
            self.assertEqual(post.call_count, 5)
            source = client.post(
                "/chat",
                headers=headers,
                json={
                    "question": "Хто називає Дніпро братом у «Розритій могилі»?",
                    "mode": "title",
                    "answer_mode": "sources",
                },
            )
            self.assertEqual(source.json()["status"], "sources")
            refused = client.post(
                "/chat",
                headers=headers,
                json={"mode": "quote", "question": "цитати немає"},
            )
            self.assertEqual(refused.json()["status"], "refused")
            self.assertEqual(post.call_count, 5)
            client.app.state.api_security.attempts.clear()
            self.assertEqual(
                client.post("/chat", headers=headers, json=body).status_code, 200
            )

    def test_failed_generation_consumes_rate_limit(self):
        key = "a" * 64
        body = {"mode": "auto", "question": "Як справи?", "allow_ungrounded": True}
        with (
            patch.dict(
                os.environ, {"KOBZAR_API_AUTH": "required", "KOBZAR_API_KEY": key}
            ),
            TestClient(main.app) as client,
            patch.object(main.requests, "post", side_effect=requests.Timeout) as post,
        ):
            for _ in range(5):
                self.assertEqual(
                    client.post(
                        "/chat", headers={"X-Kobzar-API-Key": key}, json=body
                    ).status_code,
                    504,
                )
            self.assertEqual(
                client.post(
                    "/chat", headers={"X-Kobzar-API-Key": key}, json=body
                ).status_code,
                429,
            )
            self.assertEqual(post.call_count, 5)

    def test_generation_limit_expires_after_one_minute(self):
        security = main.ApiSecurity("a" * 64)
        with patch.object(main.time, "monotonic", side_effect=[0, 0, 0, 0, 0, 59, 60]):
            for _ in range(5):
                security.check_generation_limit()
            with self.assertRaises(main.HTTPException) as error:
                security.check_generation_limit()
            self.assertEqual(error.exception.status_code, 429)
            security.check_generation_limit()

    def test_generation_limit_is_atomic(self):
        security = main.ApiSecurity("a" * 64)

        def reserve_slot(_):
            try:
                security.check_generation_limit()
                return True
            except main.HTTPException as error:
                self.assertEqual(error.status_code, 429)
                return False

        with ThreadPoolExecutor(max_workers=20) as executor:
            results = list(executor.map(reserve_slot, range(20)))
        self.assertEqual(sum(results), 5)

    @staticmethod
    def model_response():
        response = Mock()
        response.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {"content": "Дніпро."},
            "prompt_eval_count": 50,
        }
        return response

    @staticmethod
    def runpod_response(data):
        response = Mock(status_code=200)
        response.json.return_value = data
        return response

    @staticmethod
    def runpod_output():
        return {
            "status": "COMPLETED",
            "output": [
                {
                    "model": "Qwen/Qwen3.5-9B",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "<think>\n\n</think>\n\nДніпро."},
                        }
                    ],
                    "usage": {"prompt_tokens": 50},
                }
            ],
        }

    def test_runpod_config_is_validated_at_startup(self):
        for variables in (
            {"KOBZAR_GENERATION_PROVIDER": "invalid"},
            {"KOBZAR_GENERATION_PROVIDER": "runpod", "RUNPOD_ENDPOINT_ID": ""},
            {
                "KOBZAR_GENERATION_PROVIDER": "runpod",
                "RUNPOD_ENDPOINT_ID": "endpoint",
                "RUNPOD_API_KEY": "",
            },
            {
                "KOBZAR_GENERATION_PROVIDER": "runpod",
                "RUNPOD_ENDPOINT_ID": "../bad",
                "RUNPOD_API_KEY": "secret",
            },
        ):
            with (
                self.subTest(variables=variables),
                patch.dict(os.environ, variables),
                self.assertRaises(ValueError),
                TestClient(main.app),
            ):
                pass

    def test_runpod_generation_and_no_generation_paths(self):
        variables = {
            "KOBZAR_GENERATION_PROVIDER": "runpod",
            "RUNPOD_ENDPOINT_ID": "endpoint",
            "RUNPOD_API_KEY": "secret",
            "RUNPOD_MODEL": "Qwen/Qwen3.5-9B",
        }
        submit = self.runpod_response({"id": "job-1", "status": "IN_QUEUE"})
        pending = self.runpod_response({"status": "IN_PROGRESS"})
        complete = self.runpod_response(self.runpod_output())
        with (
            patch.dict(os.environ, variables),
            TestClient(main.app) as client,
            patch.object(main.requests, "post", return_value=submit) as post,
            patch.object(
                main.requests, "get", side_effect=[pending, complete, complete]
            ) as get,
            patch.object(main.time, "sleep") as sleep,
        ):
            grounded = client.post(
                "/chat",
                json={
                    "question": "Хто називає Дніпро братом у «Розритій могилі»?",
                    "mode": "title",
                },
            )
            ungrounded = client.post(
                "/chat",
                json={
                    "question": "Як справи?",
                    "mode": "auto",
                    "allow_ungrounded": True,
                },
            )
            source_only = client.post(
                "/chat",
                json={
                    "question": "Хто називає Дніпро братом у «Розритій могилі»?",
                    "mode": "title",
                    "answer_mode": "sources",
                },
            )
            refused = client.post(
                "/chat",
                json={
                    "question": "«Цей рядок існує у двох записах»",
                    "mode": "quote",
                },
            )
        self.assertEqual(grounded.status_code, 200)
        self.assertEqual(grounded.json()["answer"], "Дніпро.")
        self.assertEqual(grounded.json()["model"], "Qwen/Qwen3.5-9B")
        self.assertEqual(grounded.json()["sources"][0]["id"], 1)
        self.assertEqual(ungrounded.json()["status"], "ungrounded")
        self.assertEqual(source_only.json()["status"], "sources")
        self.assertIsNone(source_only.json()["model"])
        self.assertEqual(refused.json()["status"], "refused")
        self.assertEqual(post.call_count, 2)
        self.assertEqual(get.call_count, 3)
        sleep.assert_called_once_with(1)
        grounded_body = post.call_args_list[0].kwargs["json"]["input"]["body"]
        self.assertEqual(grounded_body["messages"][0]["content"], main.SYSTEM_PROMPT)
        self.assertIn("Дніпро, брат мій", grounded_body["messages"][1]["content"])
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["input"]["route"], "/v1/chat/completions")
        self.assertEqual(
            payload["input"]["body"]["chat_template_kwargs"], {"enable_thinking": False}
        )
        self.assertEqual(payload["policy"]["ttl"], 360000)
        self.assertEqual(
            payload["input"]["body"]["messages"][0]["content"],
            main.UNGROUNDED_SYSTEM_PROMPT,
        )

    def test_runpod_errors_do_not_retry_or_expose_secrets(self):
        variables = {
            "KOBZAR_GENERATION_PROVIDER": "runpod",
            "RUNPOD_ENDPOINT_ID": "endpoint",
            "RUNPOD_API_KEY": "secret",
        }
        submit = self.runpod_response({"id": "job-1"})
        truncated = self.runpod_output()
        truncated["output"][0]["choices"][0]["finish_reason"] = "length"
        reasoning = self.runpod_output()
        reasoning["output"][0]["choices"][0]["message"]["content"] = (
            "<think>private</think>Answer"
        )
        bad_usage = self.runpod_output()
        bad_usage["output"][0]["usage"]["prompt_tokens"] = 3936
        bad_http = self.runpod_response({})
        bad_http.raise_for_status.side_effect = requests.HTTPError("secret")
        scenarios = [
            (requests.Timeout("secret"), None, 504),
            (requests.ConnectionError("secret"), None, 502),
            (bad_http, None, 502),
            (submit, {"status": "FAILED", "error": "secret"}, 502),
            (submit, {"status": "TIMED_OUT"}, 504),
            (submit, {"status": "COMPLETED", "output": [{"error": "secret"}]}, 502),
            (submit, truncated, 502),
            (submit, reasoning, 502),
            (submit, bad_usage, 502),
        ]
        with patch.dict(os.environ, variables), TestClient(main.app) as client:
            for submission, status, expected in scenarios:
                with self.subTest(status=status, expected=expected):
                    with (
                        patch.object(
                            main.requests,
                            "post",
                            side_effect=submission
                            if isinstance(submission, Exception)
                            else None,
                            return_value=submission,
                        ) as post,
                        patch.object(
                            main.requests,
                            "get",
                            return_value=self.runpod_response(status),
                        ),
                        self.assertLogs(main.logger, level="WARNING") as logs,
                    ):
                        response = client.post(
                            "/chat",
                            json={
                                "mode": "auto",
                                "question": "Як справи?",
                                "allow_ungrounded": True,
                            },
                        )
                    self.assertEqual(response.status_code, expected)
                    self.assertNotIn("secret", response.text + str(logs.output))
                    post.assert_called_once()

    def test_runpod_queue_deadline_does_not_resubmit(self):
        config = main.GenerationConfig("runpod", "model", "endpoint", "secret")
        with (
            patch.object(
                main.requests,
                "post",
                return_value=self.runpod_response({"id": "job-1"}),
            ) as post,
            patch.object(
                main.requests,
                "get",
                return_value=self.runpod_response({"status": "IN_QUEUE"}),
            ),
            patch.object(main.time, "monotonic", side_effect=[0, 1, 359, 360]),
            patch.object(main.time, "sleep"),
            self.assertRaises(main.HTTPException) as error,
        ):
            main.generate_runpod([{"role": "user", "content": "hello"}], config)
        self.assertEqual(error.exception.status_code, 504)
        post.assert_called_once()

    def test_title_search_returns_answer_and_verified_source(self):
        with (
            TestClient(main.app) as client,
            patch.object(
                main.requests, "post", return_value=self.model_response()
            ) as post,
        ):
            response = client.post(
                "/chat",
                json={
                    "question": "Хто називає Дніпро братом у «Розритій могилі»?",
                    "mode": "title",
                },
            )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "generated")
        self.assertTrue(data["experimental"])
        self.assertEqual(data["retrieval_status"], "matched")
        self.assertEqual(data["corpus_sha256"], self.sha256)
        self.assertEqual(data["sources"][0]["id"], 1)
        self.assertEqual(
            data["sources"][0]["text"], "Дніпро, брат мій, висихає, мене покидає."
        )
        self.assertIn(
            data["sources"][0]["text"],
            post.call_args.kwargs["json"]["messages"][-1]["content"],
        )
        self.assertIn(
            "безпосередньо підтверджує",
            post.call_args.kwargs["json"]["messages"][0]["content"],
        )
        self.assertEqual(post.call_args.kwargs["json"]["options"]["temperature"], 0.2)

    def test_quote_mode_and_ambiguous_refusal_without_generation(self):
        with (
            TestClient(main.app) as client,
            patch.object(
                main.requests, "post", return_value=self.model_response()
            ) as post,
        ):
            result = client.post(
                "/chat",
                json={"mode": "quote", "question": "Звідки «Дніпро брат мій висихає»?"},
            )
            refusal = client.post(
                "/chat",
                json={
                    "mode": "quote",
                    "question": "«Цей рядок існує у двох записах»",
                    "allow_ungrounded": True,
                },
            )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["sources"][0]["id"], 1)
        self.assertIn(
            "Назва знайденого твору: «Розрита могила»",
            post.call_args.kwargs["json"]["messages"][-1]["content"],
        )
        self.assertEqual(refusal.json()["status"], "refused")
        self.assertEqual(refusal.json()["retrieval_status"], "ambiguous")
        self.assertEqual(refusal.json()["sources"], [])
        self.assertEqual(post.call_count, 1)

    def test_invalid_input_and_unknown_title_are_not_generated(self):
        with (
            TestClient(main.app) as client,
            patch.object(main.requests, "post") as post,
        ):
            self.assertEqual(
                client.post(
                    "/chat", json={"question": "  ", "mode": "title"}
                ).status_code,
                422,
            )
            self.assertEqual(
                client.post("/chat", json={"question": "x"}).status_code, 422
            )
            response = client.post(
                "/chat",
                json={
                    "question": "Про твір «Невідома назва»?",
                    "mode": "title",
                    "allow_ungrounded": True,
                },
            )
            no_fragment = client.post(
                "/chat",
                json={
                    "question": "«Розрита могила»",
                    "mode": "title",
                    "allow_ungrounded": True,
                },
            )
        self.assertEqual(response.json()["retrieval_status"], "not_found")
        self.assertEqual(response.json()["status"], "refused")
        self.assertEqual(no_fragment.json()["retrieval_status"], "no_relevant_chunk")
        self.assertEqual(no_fragment.json()["status"], "refused")
        post.assert_not_called()

    def test_opt_in_generates_for_general_and_word_definition_questions(self):
        requests_to_try = [
            {"mode": "title", "question": "Як справи?"},
            {"mode": "auto", "question": "Що означає слово «воля»?"},
        ]
        with (
            TestClient(main.app) as client,
            patch.object(
                main.requests, "post", return_value=self.model_response()
            ) as post,
        ):
            for body in requests_to_try:
                with self.subTest(body=body):
                    response = client.post(
                        "/chat", json={**body, "allow_ungrounded": True}
                    )
                    self.assertEqual(response.status_code, 200)
                    data = response.json()
                    self.assertEqual(data["status"], "ungrounded")
                    self.assertEqual(data["sources"], [])
                    self.assertEqual(data["model"], main.MODEL)
                    self.assertEqual(data["answer"], "Дніпро.")
                    messages = post.call_args.kwargs["json"]["messages"]
                    self.assertEqual(
                        messages[0]["content"], main.UNGROUNDED_SYSTEM_PROMPT
                    )
                    self.assertEqual(messages[1]["content"], body["question"])
        self.assertEqual(post.call_count, len(requests_to_try))

    def test_auto_does_not_generate_for_unmatched_or_ambiguous_quoted_sources(self):
        requests_to_try = [
            "Що відбувається у «Невідома назва»?",
            "У якому творі є «ця довга цитата відсутня в корпусі»?",
            "«Цей рядок існує у двох записах»",
        ]
        with (
            TestClient(main.app) as client,
            patch.object(main.requests, "post") as post,
        ):
            for question in requests_to_try:
                with self.subTest(question=question):
                    response = client.post(
                        "/chat",
                        json={
                            "mode": "auto",
                            "question": question,
                            "allow_ungrounded": True,
                        },
                    )
                    self.assertEqual(response.status_code, 200)
                    data = response.json()
                    self.assertEqual(data["status"], "refused")
                    self.assertEqual(data["sources"], [])
                    self.assertIsNone(data["model"])
        post.assert_not_called()

    def test_ungrounded_fallback_respects_sources_mode_and_ollama_errors(self):
        body = {"mode": "title", "question": "Як справи?", "allow_ungrounded": True}
        with TestClient(main.app) as client:
            with patch.object(main.requests, "post") as post:
                response = client.post("/chat", json={**body, "answer_mode": "sources"})
                self.assertEqual(response.json()["status"], "refused")
                post.assert_not_called()
            with patch.object(main.requests, "post", side_effect=requests.Timeout()):
                self.assertEqual(client.post("/chat", json=body).status_code, 504)
            invalid = self.model_response()
            invalid.json.return_value["done_reason"] = "length"
            with patch.object(main.requests, "post", return_value=invalid):
                self.assertEqual(client.post("/chat", json=body).status_code, 502)
            with patch.object(
                main.requests, "post", return_value=self.model_response()
            ) as post:
                self.assertEqual(client.post("/chat", json=body).status_code, 200)
                system_prompt = post.call_args.kwargs["json"]["messages"][0]["content"]
                self.assertIn("максимум двома короткими реченнями", system_prompt)
                self.assertIn(
                    "не вигадуй цитат, частоти вживання, причин", system_prompt
                )
                self.assertIn("попроси назвати твір", system_prompt)

    def test_auto_routes_quotes_and_titles_to_the_appropriate_search(self):
        with (
            TestClient(main.app) as client,
            patch.object(main.requests, "post", return_value=self.model_response()),
        ):
            chunk = client.app.state.chunks[0]
            with patch.object(
                client.app.state.hybrid_search,
                "search",
                return_value=[{"chunk": chunk, "score": 0.1}],
            ) as search:
                body = {
                    "mode": "auto",
                    "retrieval_method": "hybrid",
                    "allow_ungrounded": True,
                }
                title = client.post(
                    "/chat",
                    json={**body, "question": "Яка річка у «Розритій могилі»?"},
                )
                quote = client.post(
                    "/chat",
                    json={**body, "question": "Звідки «Дніпро брат мій висихає»?"},
                )
                general = client.post("/chat", json={**body, "question": "Як справи?"})
                ambiguous = client.post(
                    "/chat",
                    json={**body, "question": "«Цей рядок існує у двох записах»"},
                )
        self.assertEqual(title.status_code, 200)
        self.assertEqual(title.json()["status"], "generated")
        self.assertEqual(title.json()["retrieval_method"], "hybrid")
        self.assertEqual(title.json()["sources"][0]["id"], 1)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(quote.json()["status"], "generated")
        self.assertEqual(quote.json()["retrieval_method"], "lexical")
        self.assertEqual(quote.json()["sources"][0]["id"], 1)
        self.assertEqual(general.json()["status"], "ungrounded")
        self.assertEqual(general.json()["sources"], [])
        self.assertEqual(ambiguous.json()["status"], "refused")
        self.assertEqual(ambiguous.json()["retrieval_status"], "ambiguous")
        self.assertEqual(ambiguous.json()["sources"], [])
        self.assertIsNone(ambiguous.json()["model"])

    def test_frontend_lexical_search_does_not_call_embedding_service(self):
        with (
            TestClient(main.app) as client,
            patch.object(main.requests, "post", return_value=self.model_response()),
            patch.object(client.app.state.hybrid_search, "search") as hybrid,
        ):
            response = client.post(
                "/chat",
                json={
                    "question": "Хто називає Дніпро братом у «Розритій могилі»?",
                    "mode": "auto",
                    "retrieval_method": "lexical",
                    "answer_mode": "generated",
                    "allow_ungrounded": True,
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "generated")
        self.assertEqual(response.json()["retrieval_method"], "lexical")
        self.assertEqual(response.json()["sources"][0]["id"], 1)
        hybrid.assert_not_called()

    def test_auto_lists_every_matching_word_occurrence_without_generation(self):
        works: list[main.retrieval.Work] = [
            {
                "id": 10,
                "title": "Перший твір",
                "source": "https://example.org/10",
                "text": "Сад шумить.\nЗатінок саду.\nБез збігу.",
            },
            {
                "id": 11,
                "title": "Другий твір",
                "source": "https://example.org/11",
                "text": "Сади, за садами.",
            },
        ]
        with (
            TestClient(main.app) as client,
            patch.object(main.requests, "post") as post,
        ):
            client.app.state.corpus = works
            client.app.state.chunks = main.retrieval.build_chunks(works)
            body = {
                "mode": "auto",
                "retrieval_method": "hybrid",
                "allow_ungrounded": True,
            }
            response = client.post(
                "/chat",
                json={
                    **body,
                    "question": 'Знайди всі місця у творах де зустрічається слово "сад"',
                },
            )
            unquoted = client.post(
                "/chat",
                json={
                    **body,
                    "question": "знайди у творах всі випадки коли "
                    "зустрічаеється слово сад",
                },
            )
            missing = client.post(
                "/chat",
                json={
                    **body,
                    "question": 'Знайди всі місця де зустрічається слово "відсутнє"',
                },
            )

        data = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "sources")
        self.assertEqual(data["retrieval_status"], "term_matches")
        self.assertIn("Збігів з основою «сад» у корпусі: 4", data["answer"])
        self.assertIn("рядків з такими збігами: 3", data["answer"])
        self.assertEqual(
            [source["text"] for source in data["sources"]],
            ["Сад шумить.", "Затінок саду.", "Сади, за садами."],
        )
        self.assertEqual(unquoted.status_code, 200)
        self.assertEqual(unquoted.json()["retrieval_status"], "term_matches")
        self.assertEqual(unquoted.json()["sources"], data["sources"])
        self.assertIsNone(data["model"])
        self.assertEqual(missing.status_code, 200)
        self.assertEqual(missing.json()["retrieval_status"], "term_not_found")
        self.assertEqual(missing.json()["sources"], [])
        post.assert_not_called()

    def test_auto_hybrid_failure_is_not_treated_as_missing_sources(self):
        with (
            TestClient(main.app) as client,
            patch.object(
                client.app.state.hybrid_search,
                "search",
                side_effect=requests.ConnectionError("unavailable"),
            ),
            patch.object(main, "generate_answer") as generate,
        ):
            response = client.post(
                "/chat",
                json={
                    "mode": "auto",
                    "question": "Яка річка у «Розритій могилі»?",
                    "retrieval_method": "hybrid",
                    "allow_ungrounded": True,
                },
            )
        self.assertEqual(response.status_code, 502)
        generate.assert_not_called()

    def test_ollama_failure_and_truncated_answer_are_errors(self):
        request = {"mode": "quote", "question": "«Дніпро брат мій висихає»"}
        response = self.model_response()
        response.json.return_value["done_reason"] = "length"
        with TestClient(main.app) as client:
            with patch.object(main.requests, "post", side_effect=requests.Timeout()):
                self.assertEqual(client.post("/chat", json=request).status_code, 504)
            with patch.object(main.requests, "post", return_value=response):
                self.assertEqual(client.post("/chat", json=request).status_code, 502)
            response.json.return_value["done_reason"] = "stop"
            response.json.return_value["prompt_eval_count"] = 4096
            with patch.object(main.requests, "post", return_value=response):
                self.assertEqual(client.post("/chat", json=request).status_code, 502)
            with patch.object(
                main.requests, "post", side_effect=requests.ConnectionError()
            ):
                self.assertEqual(client.post("/chat", json=request).status_code, 502)

    def test_missing_corpus_fails_startup(self):
        with (
            patch.object(main, "CORPUS_PATH", Path(self.directory.name) / "missing"),
            self.assertRaises(FileNotFoundError),
            TestClient(main.app),
        ):
            pass

    def test_hybrid_search_and_sources_mode_do_not_call_chat_model(self):
        body = {
            "mode": "title",
            "question": "Яка річка у «Розритій могилі»?",
            "retrieval_method": "hybrid",
            "answer_mode": "sources",
        }
        with TestClient(main.app) as client:
            chunk = client.app.state.chunks[0]
            with (
                patch.object(
                    client.app.state.hybrid_search,
                    "search",
                    return_value=[{"chunk": chunk, "score": 0.1}],
                ) as search,
                patch.object(main.requests, "post") as post,
            ):
                response = client.post("/chat", json=body)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "sources")
        self.assertEqual(response.json()["retrieval_method"], "hybrid")
        self.assertEqual(response.json()["sources"][0]["id"], 1)
        self.assertIsNone(response.json()["model"])
        self.assertIn("можуть не містити відповіді", response.json()["answer"])
        self.assertEqual(search.call_count, 1)
        post.assert_not_called()

    def test_hybrid_failure_is_explicit_and_never_falls_back(self):
        with TestClient(main.app) as client:
            with (
                patch.object(
                    client.app.state.hybrid_search,
                    "search",
                    side_effect=requests.ConnectionError("unavailable"),
                ),
                patch.object(main, "generate_answer") as generate,
            ):
                response = client.post(
                    "/chat",
                    json={
                        "mode": "title",
                        "question": "Що у «Розритій могилі»?",
                        "retrieval_method": "hybrid",
                    },
                )
            self.assertEqual(response.status_code, 502)
            generate.assert_not_called()
            self.assertEqual(
                client.post(
                    "/chat",
                    json={
                        "mode": "quote",
                        "question": "«Дніпро брат мій висихає»",
                        "retrieval_method": "hybrid",
                    },
                ).status_code,
                422,
            )

    def test_invalid_embedding_service_response_and_timeout_are_errors(self):
        body = {
            "mode": "title",
            "question": "Що у «Розритій могилі»?",
            "retrieval_method": "hybrid",
        }
        response = Mock()
        response.json.return_value = {"models": [None]}
        with (
            TestClient(main.app) as client,
            patch.object(main, "generate_answer") as generate,
        ):
            with patch("backend.hybrid.requests.get", return_value=response):
                self.assertEqual(client.post("/chat", json=body).status_code, 502)
            with patch("backend.hybrid.requests.get", side_effect=requests.Timeout()):
                self.assertEqual(client.post("/chat", json=body).status_code, 504)
            generate.assert_not_called()

    def test_sources_mode_preserves_quote_refusal(self):
        with (
            TestClient(main.app) as client,
            patch.object(main.requests, "post") as post,
        ):
            result = client.post(
                "/chat",
                json={
                    "mode": "quote",
                    "question": "«Цей рядок існує у двох записах»",
                    "answer_mode": "sources",
                },
            )
        self.assertEqual(result.json()["status"], "refused")
        self.assertEqual(result.json()["retrieval_status"], "ambiguous")
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
