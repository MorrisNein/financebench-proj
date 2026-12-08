import json
import tempfile
import unittest
from pathlib import Path

import httpx
from openai import OpenAI

from financebench_project.config import Profile
from financebench_project.llm import CallLogger, LLMClient, ReplayClient, ReplayMiss


class ClientTests(unittest.TestCase):
    def test_sdk_logging_and_replay(self):
        seen = []
        def handle(request):
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "gen-test", "object": "chat.completion", "created": 1,
                "model": "provider/resolved", "choices": [{"index": 0,
                    "message": {"role": "assistant", "content": "42"},
                    "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                          "total_tokens": 12, "cost": 0.001}})
        profile = Profile(name="test", description="", base_url="https://example.test/v1",
                          api_key="secret-test", model="provider/test")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.jsonl"
            with LLMClient(profile, CallLogger(path)) as client:
                client._client.close()
                client._client = OpenAI(api_key=profile.api_key, base_url=profile.base_url,
                    http_client=httpx.Client(transport=httpx.MockTransport(handle)))
                messages = [{"role": "user", "content": "question"}]
                response = client.chat(messages, meta={"financebench_id": "test-id"})
                self.assertTrue(response.ok)
                self.assertEqual(response.cost_usd, 0.001)
                self.assertEqual(response.resolved_model, "provider/resolved")
            self.assertEqual(len(seen), 1)
            self.assertNotIn("secret-test", path.read_text())
            self.assertNotIn("secret-test", repr(profile))
            replay = ReplayClient(path)
            self.assertEqual(replay.chat(messages).content, "42")
            with self.assertRaises(ReplayMiss):
                replay.chat(messages)
            with self.assertRaises(ReplayMiss):
                ReplayClient(path).chat([{"role": "user", "content": "changed"}])

    def test_missing_configuration_fails_before_network(self):
        profile = Profile(name="test", description="", base_url="https://example.test",
                          api_key="", model="")
        with self.assertRaises(ValueError):
            LLMClient(profile)

    def test_error_is_logged_and_key_is_redacted(self):
        profile = Profile(name="test", description="", base_url="https://example.test",
                          api_key="secret-test", model="test")
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calls.jsonl"
            with LLMClient(profile, CallLogger(path)) as client:
                with patch.object(client._client.chat.completions, "create",
                                  side_effect=RuntimeError("secret-test failed")):
                    response = client.chat([])
            self.assertFalse(response.ok)
            self.assertIsNone(response.cost_usd)
            self.assertNotIn("secret-test", path.read_text())


if __name__ == "__main__":
    unittest.main()
