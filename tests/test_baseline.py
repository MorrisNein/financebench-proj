"""Format retries preserve evidence and stop at the configured boundary."""
import tempfile
import unittest
from pathlib import Path

from financebench_project.baseline import run_gold_context, answer_response_format, BaselineAnswer, check_v2_response
from financebench_project.data import load_questions
from financebench_project.llm import ChatResponse
from financebench_project.schema import FinanceBenchQuestion

VALID = '{"answer":"42","explanation":"Calculation","evidence_ids":[1]}'


class ScriptedClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.formats = []

    def chat(self, messages, meta=None, response_format=None):
        self.formats.append(response_format)
        self.calls.append(([dict(m) for m in messages], dict(meta)))
        return next(self.responses)


def response(content, error=None):
    return ChatResponse(content=content, error=error, finish_reason="stop",
                        model="fake", profile="fake", latency_s=1,
                        prompt_tokens=10, completion_tokens=5)


class RetryTests(unittest.TestCase):
    def run_script(self, responses, max_attempts=3, version="v1"):
        client = ScriptedClient(responses)
        question = FinanceBenchQuestion.model_validate(load_questions()[0])
        with tempfile.TemporaryDirectory() as folder:
            result = run_gold_context([question], client, Path(folder) / "answers.jsonl",
                                      max_attempts=max_attempts, version=version)
        return result.iloc[0], client

    def test_feedback_recovers_and_stops(self):
        row, client = self.run_script([response('not JSON'), response('{}'), response(VALID)])
        self.assertFalse(row.first_schema_valid)
        self.assertTrue(row.final_schema_valid)
        self.assertEqual(row.attempt_count, 3)
        self.assertEqual(row.total_prompt_tokens, 30)
        self.assertEqual(client.calls[0][0][:2], client.calls[-1][0][:2])
        self.assertIn('not JSON', client.calls[1][0][-2]['content'])
        self.assertIn('validation', client.calls[1][0][-1]['content'])
        self.assertIn('Field required', client.calls[2][0][-1]['content'])

    def test_first_valid_needs_no_retry(self):
        row, client = self.run_script([response(VALID)])
        self.assertEqual(row.attempt_count, 1)
        self.assertTrue(row.first_schema_valid)

    def test_attempt_limit(self):
        row, client = self.run_script([response('{}')] * 3)
        self.assertEqual(len(client.calls), 3)
        self.assertFalse(row.final_schema_valid)

    def test_baseline_still_makes_one_call(self):
        row, client = self.run_script([response('{}')], max_attempts=1)
        self.assertEqual(len(client.calls), 1)

    def test_connection_failure_is_not_format_retry(self):
        row, client = self.run_script([response('', error='Connection refused')])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(row.error, 'Connection refused')


class StructuredRetryTests(RetryTests):
    def test_v2_schema_and_field_guide(self):
        row, client = self.run_script([response(VALID)], version="v2")
        schema = client.formats[0]["json_schema"]
        self.assertTrue(schema["strict"])
        self.assertEqual(schema["schema"], BaselineAnswer.model_json_schema())
        self.assertFalse(schema["schema"]["additionalProperties"])
        self.assertIn("Field definitions", client.calls[0][0][0]["content"])
        self.assertEqual(row.status, "valid_first")
        self.assertEqual(row.version, "v2")

    def test_unknown_excerpt_repaired(self):
        row, client = self.run_script([
            response('{"answer":"42","explanation":"x","evidence_ids":[9999]}'),
            response(VALID),
        ], version="v2")
        self.assertEqual(row.status, "valid_after_retry")
        self.assertTrue(row.first_schema_valid)
        self.assertFalse(row.first_valid)
        self.assertTrue(row.final_valid)
        self.assertIn("9999", client.calls[1][0][-1]["content"])

    def test_truncated_but_parseable_is_not_valid(self):
        truncated = response(VALID)
        truncated.finish_reason = "length"
        row, client = self.run_script([truncated, response(VALID)], version="v2")
        self.assertEqual(row.attempt_count, 2)
        self.assertEqual(row.attempts[0]["error_type"], "truncated")

    def test_exhaustion_has_explicit_failure_status(self):
        row, client = self.run_script([response('{}')] * 3, version="v2")
        self.assertEqual(row.status, "needs_review")
        self.assertFalse(row.final_valid)

    def test_blank_and_duplicate_excerpts_fail_local_rules(self):
        q = FinanceBenchQuestion.model_validate(load_questions()[0])
        check = check_v2_response(response('{"answer":" ","explanation":"x","evidence_ids":[1,1]}'), q)
        self.assertTrue(check["schema_valid"])
        self.assertFalse(check["valid"])
        self.assertIn("blank", check["validation_error"])
        self.assertIn("unique", check["validation_error"])
