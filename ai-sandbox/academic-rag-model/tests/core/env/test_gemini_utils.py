import os
import tempfile
import unittest
from unittest.mock import patch

from core.env.gemini_utils import (
    extract_retry_delay_seconds,
    get_gemini_client,
    load_json_cache,
    save_json_cache,
)


class TestExtractRetryDelaySeconds(unittest.TestCase):
    def test_parses_retryDelay_field_from_real_429_response(self):
        # Verbatim shape from a real 429 hit against gemini-3.6-flash.
        error_text = (
            "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, "
            "'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
            "'retryDelay': '52s'}]}}"
        )
        self.assertEqual(extract_retry_delay_seconds(error_text), 52.0)

    def test_parses_fractional_retry_in_phrasing(self):
        error_text = "Please retry in 45.368129527s."
        self.assertAlmostEqual(extract_retry_delay_seconds(error_text), 45.368129527)

    def test_returns_none_when_no_delay_present(self):
        self.assertIsNone(extract_retry_delay_seconds("some unrelated error"))

    def test_accepts_exception_object_not_just_string(self):
        error = RuntimeError("429 RESOURCE_EXHAUSTED ... 'retryDelay': '16s' ...")
        self.assertEqual(extract_retry_delay_seconds(error), 16.0)


class TestJsonCache(unittest.TestCase):
    def test_round_trips_through_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache.json")
            data = {"pg_1_x.jpeg": {"skip": False, "description": "A plot."}}
            save_json_cache(path, data)
            loaded = load_json_cache(path)
            self.assertEqual(loaded, data)

    def test_missing_file_returns_empty_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "does_not_exist.json")
            self.assertEqual(load_json_cache(path), {})

    def test_malformed_file_returns_empty_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cache.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("{not valid json")
            self.assertEqual(load_json_cache(path), {})


class TestGetGeminiClient(unittest.TestCase):
    def test_defaults_to_gemini_api_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "your-free-key"}, clear=False):
            with patch("google.genai.Client") as mock_client_cls:
                get_gemini_client()
                mock_client_cls.assert_called_once_with(api_key="your-free-key")

    def test_uses_paid_key_when_requested(self):
        # Real finding, 2026-09-23: GEMINI_API_KEY can be swapped to a
        # free-tier key for other work while PAID_GEMINI_KEY stays
        # reserved for real pipeline runs -- key_env_var lets a caller
        # opt into that second key explicitly.
        with patch.dict(
            os.environ, {"GEMINI_API_KEY": "your-free-key", "PAID_GEMINI_KEY": "your-paid-key"}, clear=False,
        ):
            with patch("google.genai.Client") as mock_client_cls:
                get_gemini_client(key_env_var="PAID_GEMINI_KEY")
                mock_client_cls.assert_called_once_with(api_key="your-paid-key")

    def test_returns_none_and_names_the_missing_var(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(get_gemini_client(key_env_var="PAID_GEMINI_KEY"))


if __name__ == "__main__":
    unittest.main()
