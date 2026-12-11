import unittest
from unittest.mock import Mock, patch

from backend import start


class OllamaStartupTests(unittest.TestCase):
    def test_wait_for_embedding_model_accepts_bge_m3(self):
        response = Mock()
        response.json.return_value = {"models": [{"name": "bge-m3:latest"}]}
        with patch("backend.start.requests.get", return_value=response):
            start.wait_for_embedding_model(Mock(poll=Mock(return_value=None)))
        response.raise_for_status.assert_called_once_with()

    def test_wait_for_embedding_model_fails_if_model_is_missing(self):
        response = Mock()
        response.json.return_value = {"models": [{"name": "qwen3.5:9b"}]}
        with (
            patch("backend.start.requests.get", return_value=response),
            self.assertRaisesRegex(RuntimeError, "bge-m3:latest"),
        ):
            start.wait_for_embedding_model(Mock(poll=Mock(return_value=None)))


if __name__ == "__main__":
    unittest.main()
