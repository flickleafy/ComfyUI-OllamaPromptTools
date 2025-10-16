import base64
import contextlib
import io
import importlib.util
import json
import sys
import unittest
import urllib.error
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch

import torch


PACKAGE_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = PACKAGE_DIR / "ollama_client.py"
SPEC = importlib.util.spec_from_file_location("ollama_prompt_tools_client", MODULE_PATH)
ollama_client = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ollama_client
SPEC.loader.exec_module(ollama_client)


def long_generated_text():
    return "descriptive " * 260


def too_long_generated_text():
    word = "descriptive "
    return word * (ollama_client.MAX_GENERATED_CHARACTERS // len(word) + 2)


class OllamaClientTests(unittest.TestCase):
    def test_get_model_names_moves_default_first_and_falls_back(self):
        original_request_json = ollama_client._request_json

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            return {
                "models": [
                    {"name": "other:model"},
                    {"model": ollama_client.DEFAULT_MODEL},
                ]
            }

        try:
            ollama_client._request_json = fake_request_json
            self.assertEqual(
                ollama_client.get_model_names("http://127.0.0.1:11434"),
                [ollama_client.DEFAULT_MODEL, "other:model"],
            )

            def failing_request_json(method, url, payload=None, timeout_seconds=30):
                raise ollama_client.OllamaRequestError("offline")

            ollama_client._request_json = failing_request_json
            self.assertEqual(ollama_client.get_model_names("http://127.0.0.1:11434"), [ollama_client.DEFAULT_MODEL])
        finally:
            ollama_client._request_json = original_request_json

    def test_resolve_model_prefers_override(self):
        self.assertEqual(ollama_client.resolve_model("dropdown:model", " override:model "), "override:model")
        self.assertEqual(ollama_client.resolve_model("dropdown:model", ""), "dropdown:model")
        self.assertEqual(ollama_client.resolve_model("", ""), ollama_client.DEFAULT_MODEL)

    def test_build_options_model_defaults_sends_num_predict_and_shared_draft_setting(self):
        options = ollama_client.build_options(
            "model_defaults",
            128,
            0.7,
            20,
            0.95,
            0.0,
            1.0,
            1.5,
            42,
        )
        self.assertEqual(
            options,
            {
                "num_predict": 128,
                "draft_num_predict": ollama_client.DEFAULT_DRAFT_NUM_PREDICT,
            },
        )

    def test_build_options_custom_includes_sampling_and_optional_seed(self):
        options = ollama_client.build_options(
            "custom",
            256,
            0.5,
            80,
            0.9,
            0.1,
            1.2,
            0.3,
            123,
        )
        self.assertEqual(
            options,
            {
                "num_predict": 256,
                "draft_num_predict": ollama_client.DEFAULT_DRAFT_NUM_PREDICT,
                "temperature": 0.5,
                "top_k": 80,
                "top_p": 0.9,
                "min_p": 0.1,
                "repeat_penalty": 1.2,
                "presence_penalty": 0.3,
                "seed": 123,
            },
        )

        no_seed = ollama_client.build_options("custom", 64, 0.7, 20, 0.95, 0.0, 1.0, 1.5, -1)
        self.assertEqual(no_seed["draft_num_predict"], ollama_client.DEFAULT_DRAFT_NUM_PREDICT)
        self.assertNotIn("seed", no_seed)

    def test_strip_think_tags_removes_closed_unclosed_and_stray_tags(self):
        text = "A <think>hidden reasoning</think>visible</think>\nB <think>unfinished"
        self.assertEqual(ollama_client.strip_think_tags(text), "A visible\nB")

    def test_image_tensor_to_base64_png_encodes_first_batch_item(self):
        image = torch.zeros((2, 2, 2, 3), dtype=torch.float32)
        image[0, 0, 0, 0] = 1.0
        encoded = ollama_client.image_tensor_to_base64_png(image)
        raw = base64.b64decode(encoded)
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_generate_text_posts_generate_payload(self):
        original_request_json = ollama_client._request_json
        calls = []

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            calls.append((method, url, payload, timeout_seconds))
            return {"response": long_generated_text()}

        try:
            ollama_client._request_json = fake_request_json
            value = ollama_client.generate_text("http://localhost:11434", {"model": "m"}, timeout_seconds=7)
        finally:
            ollama_client._request_json = original_request_json

        self.assertEqual(value, long_generated_text())
        self.assertEqual(calls[0][0], "POST")
        self.assertTrue(calls[0][1].endswith("/api/generate"))
        self.assertEqual(calls[0][2], {"model": "m"})
        self.assertEqual(calls[0][3], 7)
        self.assertEqual(len(calls), 1)

    def test_generate_text_retries_request_errors_then_returns_success(self):
        original_request_json = ollama_client._request_json
        calls = []

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            calls.append((method, url, payload, timeout_seconds))
            if len(calls) < 3:
                raise ollama_client.OllamaRequestError("temporary failure")
            return {"response": long_generated_text()}

        try:
            ollama_client._request_json = fake_request_json
            value = ollama_client.generate_text("http://localhost:11434", {"model": "m"}, timeout_seconds=7)
        finally:
            ollama_client._request_json = original_request_json

        self.assertEqual(value, long_generated_text())
        self.assertEqual(len(calls), 3)

    def test_explicit_thinking_rejection_drops_only_think_on_retry(self):
        for generate in (ollama_client.generate_text, ollama_client.generate_text_streaming):
            for thinking in (False, True):
                with self.subTest(generate=generate.__name__, thinking=thinking):
                    payload = {"model": "m", "prompt": "prompt", "think": thinking, "options": {"num_predict": 512}}
                    error = urllib.error.HTTPError(
                        "http://localhost/api/generate", 400, "Bad Request", {},
                        io.BytesIO(b'{"error":"registry.ollama.ai/library/m:latest does not support thinking"}'),
                    )
                    success = io.BytesIO(json.dumps({"response": long_generated_text(), "done": True}).encode())
                    with patch("urllib.request.urlopen", side_effect=[error, success]) as request:
                        value = generate("localhost", payload, max_attempts=2)
                    self.assertEqual(value, long_generated_text())
                    self.assertIs(payload["think"], thinking)
                    initial, retry = (json.loads(call.args[0].data) for call in request.call_args_list)
                    self.assertIs(initial.pop("think"), thinking)
                    self.assertEqual(retry, initial)

    def test_unrelated_request_error_preserves_explicit_false_on_retry(self):
        for code, reason in [(400, "model does not support vision"), (500, "model does not support thinking")]:
            with self.subTest(code=code):
                error = urllib.error.HTTPError("http://localhost/api/generate", code, reason, {}, io.BytesIO(reason.encode()))
                success = io.BytesIO(json.dumps({"response": long_generated_text(), "done": True}).encode())
                with patch("urllib.request.urlopen", side_effect=[error, success]) as request:
                    ollama_client.generate_text_streaming("localhost", {"model": "m", "think": False}, max_attempts=2)
                for call in request.call_args_list:
                    self.assertIs(json.loads(call.args[0].data)["think"], False)

    def test_thinking_rejection_respects_single_attempt_limit(self):
        error = urllib.error.HTTPError(
            "http://localhost/api/generate", 400, "Bad Request", {},
            io.BytesIO(b'{"error":"model does not support thinking"}'),
        )
        with patch("urllib.request.urlopen", side_effect=error) as request:
            with self.assertRaisesRegex(ollama_client.OllamaRequestError, "does not support thinking"):
                ollama_client.generate_text_streaming("localhost", {"model": "m", "think": True}, max_attempts=1)
        request.assert_called_once()

    def test_generate_text_retries_short_text_after_removing_thinking_tags(self):
        original_request_json = ollama_client._request_json
        calls = []

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            calls.append((method, url, payload, timeout_seconds))
            if len(calls) < 3:
                return {"response": "<think>" + long_generated_text() + "</think>short visible text"}
            return {"response": long_generated_text()}

        try:
            ollama_client._request_json = fake_request_json
            value = ollama_client.generate_text("http://localhost:11434", {"model": "m"}, timeout_seconds=7)
        finally:
            ollama_client._request_json = original_request_json

        self.assertEqual(value, long_generated_text())
        self.assertEqual(len(calls), 3)

    def test_generate_text_raises_after_three_short_outputs(self):
        original_request_json = ollama_client._request_json
        calls = []

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            calls.append((method, url, payload, timeout_seconds))
            return {"response": "short visible text"}

        try:
            ollama_client._request_json = fake_request_json
            with self.assertRaises(ollama_client.OllamaRequestError) as ctx:
                ollama_client.generate_text("http://localhost:11434", {"model": "m"}, timeout_seconds=7)
        finally:
            ollama_client._request_json = original_request_json

        self.assertEqual(len(calls), 3)
        self.assertIn("too short", str(ctx.exception))

    def test_generate_text_failure_prints_terminal_message(self):
        original_request_json = ollama_client._request_json

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            raise ollama_client.OllamaRequestError("temporary failure")

        try:
            ollama_client._request_json = fake_request_json
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                with self.assertRaises(ollama_client.OllamaRequestError):
                    ollama_client.generate_text(
                        "http://localhost:11434",
                        {"model": "m"},
                        timeout_seconds=7,
                        max_attempts=1,
                    )
        finally:
            ollama_client._request_json = original_request_json

        output = stdout.getvalue()
        self.assertIn("[ComfyUI-OllamaPromptTools]", output)
        self.assertIn("temporary failure", output)
        self.assertIn("failed after 1 attempts", output)
        self.assertIn("Processing time:", output)

    def test_generate_text_success_prints_processing_time(self):
        original_request_json = ollama_client._request_json

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            return {"response": long_generated_text()}

        try:
            ollama_client._request_json = fake_request_json
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                value = ollama_client.generate_text(
                    "http://localhost:11434",
                    {"model": "m"},
                    timeout_seconds=7,
                    max_attempts=1,
                )
        finally:
            ollama_client._request_json = original_request_json

        self.assertEqual(value, long_generated_text())
        output = stdout.getvalue()
        self.assertIn("Ollama generation completed", output)
        self.assertIn("Processing time:", output)

    def test_generate_text_retries_long_text_after_removing_thinking_tags(self):
        original_request_json = ollama_client._request_json
        calls = []

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            calls.append((method, url, payload, timeout_seconds))
            if len(calls) < 3:
                return {"response": "<think>hidden reasoning</think>" + too_long_generated_text()}
            return {"response": long_generated_text()}

        try:
            ollama_client._request_json = fake_request_json
            value = ollama_client.generate_text("http://localhost:11434", {"model": "m"}, timeout_seconds=7)
        finally:
            ollama_client._request_json = original_request_json

        self.assertEqual(value, long_generated_text())
        self.assertEqual(len(calls), 3)

    def test_generate_text_streaming_collects_chunks_and_reports_progress(self):
        original_request_json_stream = ollama_client._request_json_stream
        calls = []
        progress_events = []

        def fake_request_json_stream(method, url, payload=None, timeout_seconds=30):
            calls.append((method, url, payload, timeout_seconds))
            yield {"response": "descriptive " * 130}
            yield {"response": "descriptive " * 130}
            yield {"done": True, "eval_count": 260}

        try:
            ollama_client._request_json_stream = fake_request_json_stream
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                value = ollama_client.generate_text_streaming(
                    "http://localhost:11434",
                    {"model": "m", "stream": False},
                    timeout_seconds=7,
                    progress_callback=progress_events.append,
                )
        finally:
            ollama_client._request_json_stream = original_request_json_stream

        self.assertEqual(value, long_generated_text())
        self.assertIn("Ollama streaming generation completed", stdout.getvalue())
        self.assertIn("Processing time:", stdout.getvalue())
        self.assertEqual(calls[0][0], "POST")
        self.assertTrue(calls[0][1].endswith("/api/generate"))
        self.assertTrue(calls[0][2]["stream"])
        self.assertEqual(calls[0][3], 7)
        self.assertEqual([event["type"] for event in progress_events], ["attempt_start", "token", "token", "stream_done", "attempt_success"])

    def test_generate_text_streaming_retries_short_output(self):
        original_request_json_stream = ollama_client._request_json_stream
        calls = []
        progress_events = []

        def fake_request_json_stream(method, url, payload=None, timeout_seconds=30):
            calls.append((method, url, payload, timeout_seconds))
            if len(calls) < 3:
                yield {"response": "short visible text"}
                yield {"done": True}
                return
            yield {"response": long_generated_text()}
            yield {"done": True}

        try:
            ollama_client._request_json_stream = fake_request_json_stream
            value = ollama_client.generate_text_streaming(
                "http://localhost:11434",
                {"model": "m"},
                timeout_seconds=7,
                progress_callback=progress_events.append,
            )
        finally:
            ollama_client._request_json_stream = original_request_json_stream

        self.assertEqual(value, long_generated_text())
        self.assertEqual(len(calls), 3)
        self.assertEqual([event["type"] for event in progress_events].count("attempt_retry"), 2)
        self.assertEqual(progress_events[-1]["type"], "attempt_success")

    def test_generate_text_raises_after_three_long_outputs(self):
        original_request_json = ollama_client._request_json
        calls = []

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            calls.append((method, url, payload, timeout_seconds))
            return {"response": too_long_generated_text()}

        try:
            ollama_client._request_json = fake_request_json
            with self.assertRaises(ollama_client.OllamaRequestError) as ctx:
                ollama_client.generate_text("http://localhost:11434", {"model": "m"}, timeout_seconds=7)
        finally:
            ollama_client._request_json = original_request_json

        self.assertEqual(len(calls), 3)
        self.assertIn("too long", str(ctx.exception))

    def test_show_model_and_vision_validation_use_api_show(self):
        original_request_json = ollama_client._request_json
        calls = []

        def fake_request_json(method, url, payload=None, timeout_seconds=30):
            calls.append((method, url, payload, timeout_seconds))
            return {"capabilities": ["completion"]}

        try:
            ollama_client._request_json = fake_request_json
            with self.assertRaises(ollama_client.OllamaRequestError):
                ollama_client.require_vision_support("text-only", "http://localhost:11434", timeout_seconds=5)
        finally:
            ollama_client._request_json = original_request_json

        self.assertEqual(calls[0][0], "POST")
        self.assertTrue(calls[0][1].endswith("/api/show"))
        self.assertEqual(calls[0][2], {"model": "text-only"})
        self.assertEqual(calls[0][3], 5)

    def test_optional_metadata_lookup_handles_broken_responses(self):
        for response in (IncompleteRead(b"{"), ConnectionResetError(), io.BytesIO(b"\xff"), io.BytesIO(b"[]")):
            with self.subTest(response=response):
                with patch("urllib.request.urlopen", side_effect=[response]) as request:
                    info = ollama_client.get_generation_model_info("m", "localhost", timeout_seconds=2)
                self.assertIsNone(info)
                self.assertEqual(request.call_args.kwargs["timeout"], 2)

    def test_thinking_option_across_ollama_model_metadata_versions(self):
        cases = [
            ({"capabilities": ["completion", "thinking"]}, True),
            ({"capabilities": ["completion", "vision"]}, False),
            ({"thinking": {"values": [False], "default": False}}, False),
            ({"thinking": {"values": [False, True], "default": True}}, True),
            ({"thinking": {"values": [False, "low", "medium"], "default": "medium"}}, True),
            ({}, True),
            ({"capabilities": []}, True),
            ({"capabilities": "completion"}, True),
            ({"capabilities": [None]}, True),
            ({"thinking": {"values": []}}, True),
        ]
        for info, send_think in cases:
            for thinking in (False, True):
                with self.subTest(info=info, thinking=thinking):
                    payload = ollama_client.build_generate_payload(
                        "model", "prompt", "", [], thinking, "", {}, model_info=info
                    )
                    if send_think:
                        self.assertIs(payload["think"], thinking)
                    else:
                        self.assertNotIn("think", payload)

    def test_build_generate_payload_omits_empty_optional_fields(self):
        payload = ollama_client.build_generate_payload(
            "model",
            "prompt",
            "",
            [],
            True,
            "",
            {"num_predict": 8},
        )
        self.assertEqual(
            payload,
            {
                "model": "model",
                "prompt": "prompt",
                "stream": False,
                "think": True,
                "options": {"num_predict": 8},
            },
        )

        payload = ollama_client.build_generate_payload(
            "model",
            "prompt",
            "system",
            ["image"],
            False,
            "10m",
            {"num_predict": 8},
        )
        self.assertEqual(payload["system"], "system")
        self.assertEqual(payload["images"], ["image"])
        self.assertEqual(payload["keep_alive"], "10m")
        self.assertFalse(payload["think"])


if __name__ == "__main__":
    unittest.main()
