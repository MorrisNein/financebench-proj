"""Comparisons use shared format criteria and include the cost of retries."""
import unittest
import pandas as pd
from financebench_project.report import compare_formats

VALID = '{"answer":"x","explanation":"y","evidence_ids":[1]}'


def attempt(text):
    return dict(prediction=text, error=None, latency_s=2, prompt_tokens=10,
                completion_tokens=5, cost_usd=None)


def result(qid, texts):
    attempts = [attempt(t) for t in texts]
    return dict(financebench_id=qid, question_reasoning=None,
                attempts=attempts, **attempts[-1])


class ComparisonTests(unittest.TestCase):
    def test_shared_schema_and_retry_totals(self):
        v1 = pd.DataFrame([result('a', ['bad']), result('b', [VALID])])
        v2 = pd.DataFrame([result('b', [VALID]), result('a', ['bad', VALID])])
        table, slices, paired = compare_formats({'v1': v1, 'v2': v2})
        self.assertEqual(table.loc['v1', 'schema final, %'], 50)
        self.assertEqual(table.loc['v2', 'schema first, %'], 50)
        self.assertEqual(table.loc['v2', 'schema final, %'], 100)
        self.assertEqual(table.loc['v2', 'recovered'], 1)
        self.assertEqual(table.loc['v2', 'calls'], 3)
        self.assertEqual(table.loc['v2', 'total s'], 6)
        self.assertEqual(table.loc['v2', 'total tokens'], 45)
        self.assertFalse(paired.loc['a', 'v1'])
        self.assertTrue(paired.loc['a', 'v2'])
        self.assertEqual(slices.loc[('Not specified', 'v1'), 'n'], 2)
        self.assertTrue(pd.isna(table.loc['v2', 'API cost, USD']))

    def test_different_question_sets_rejected(self):
        with self.assertRaisesRegex(ValueError, 'same question IDs'):
            compare_formats({'v1': pd.DataFrame([result('a', [VALID])]),
                             'v2': pd.DataFrame([result('b', [VALID])])})

    def test_api_failures_in_denominator(self):
        row = result('a', [''])
        row['error'] = row['attempts'][0]['error'] = 'Connection refused'
        table, _, _ = compare_formats({'v1': pd.DataFrame([row])})
        self.assertEqual(table.loc['v1', 'API errors'], 1)
        self.assertEqual(table.loc['v1', 'schema final, %'], 0)

    def test_null_errors_loaded_by_pandas_are_not_failures(self):
        row = result('a', [VALID])
        row.pop('attempts')
        row['error'] = float('nan')
        table, _, _ = compare_formats({'v1': pd.DataFrame([row])})
        self.assertEqual(table.loc['v1', 'API errors'], 0)
        self.assertEqual(table.loc['v1', 'schema final, %'], 100)
