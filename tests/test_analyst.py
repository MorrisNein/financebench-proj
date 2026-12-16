from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from financebench_project import PROJECT_ROOT
from financebench_project.analyst import (
    Answer, FilingSearch, SearchResult, answer, calculate, messages, validate,
)
from financebench_project.demo import render_note
from financebench_project.llm import ChatResponse, ReplayClient
from financebench_project.report_selection import ReportChoice
from financebench_project.retrieval import PageHit, build_page_index


class AnalystTests(unittest.TestCase):
    def setUp(self):
        self.page = PageHit("ABC_2023_10K", 34, "Adjusted EBIT     1,608\nFiscal year 2023", 1, 4.)
        self.result = SearchResult("What was EBIT?", ReportChoice("ABC", 2023, self.page.document, "10k"),
                                   [self.page])
        self.note = {
            "claims": [{"text": "The 10-K on page 35 shows Adjusted EBIT of 1,608 for FY2023.",
                        "excerpt_ids": [1], "general_knowledge_ids": [], "expression": "", "decimals": 0}],
            "evidences": [{"excerpt_id": 1, "quote": "Adjusted EBIT 1,608"}],
            "general_knowledge": [], "evidence_gap": "",
        }

    def check_note(self):
        return validate(Answer.model_validate(self.note), [self.page])

    def test_numeric_claims_and_page_numbers_are_distinct(self):
        self.assertEqual(self.check_note(), [])
        for bad in ["On page 34 the figure is 1,608.", "On page 35 the figure is 35.", "EBIT is 2,018."]:
            self.note["claims"][0]["text"] = bad
            with self.assertRaises(ValueError):
                self.check_note()

    def test_unknown_reference_and_wrong_quote(self):
        for evidence in [{"excerpt_id": 0, "quote": "1,608"}, {"excerpt_id": 1, "quote": "EBITDA 1,608"},
                         {"excerpt_id": 2, "quote": "1,608"}, {"excerpt_id": 1, "quote": " "}]:
            self.note["evidences"] = [evidence]
            with self.assertRaises(ValueError):
                self.check_note()

    def test_calculator_operands_rounding_and_invalid_input(self):
        self.assertEqual(calculate("6489 / ((282 + 253) / 2)", 2, "6,489\n253 282"), "24.26")
        self.assertEqual(calculate("-1.005", 2, "1.005"), "-1.01")
        for bad in ["1/0", "1/(2-2)", "2**4", "1//2", "7+1", "999", "float(1)", "1+(", "(1,2)", "1"*125]:
            with self.assertRaises(ValueError):
                calculate(bad, 1, "0")

    def test_signed_result_must_end_a_claim(self):
        claim = self.note["claims"][0]
        claim.update(text="Result = -804.", expression="-1608/2")
        self.assertEqual(self.check_note()[0]["result"], "-804")
        for wrong in ("Result = 804.", "Result = -804 or 3."):
            claim["text"] = wrong
            with self.assertRaises(ValueError):
                self.check_note()

    def test_repeat_formula_only_when_it_is_identical(self):
        claim = self.note["claims"][0]
        claim.update(text="Result = 804 ($1,608 / 2).", expression="1608/2")
        self.assertEqual(self.check_note()[0]["result"], "804")
        claim["text"] = "Result = 804 ($1,608 / 4)."
        with self.assertRaises(ValueError):
            self.check_note()

    def test_percentage_ratio_must_restate_the_exact_operands_and_scale(self):
        self.page = replace(self.page, text="Earnings 5,144 Sales 25,530")
        self.note["evidences"][0]["quote"] = self.page.text
        claim = self.note["claims"][0]
        claim.update(expression="5144 / 25530 * 100", decimals=2, text="20.15% ($5,144M / $25,530M).")
        self.assertEqual(self.check_note()[0]["result"], "20.15")
        for text in ["20.15% ($5,144M / $25,530B).", "20.15% ($5,144M / $22,530M).", "20.14% ($5,144M / $25,530M)."]:
            claim["text"] = text
            with self.assertRaises(ValueError):
                self.check_note()

    def test_quarter_is_metadata_and_claim_cannot_reverse_a_dollar_ranking(self):
        self.page = replace(self.page, document="ABC_2023Q2_10Q", text="Income 1,608 1,214")
        self.note["evidences"][0]["quote"] = self.page.text
        claim = self.note["claims"][0]
        claim["text"] = "In Q2, A had the highest income at $1,608 million, ahead of B at $1,214 million."
        self.assertEqual(self.check_note(), [])
        claim["text"] = "In Q2, B had the highest income at $1,214 million, ahead of A at $1,608 million."
        with self.assertRaisesRegex(ValueError, "ranking"):
            self.check_note()
        claim["text"] = "In Q2, B had the highest income at $1,214 million."
        with self.assertRaisesRegex(ValueError, "comparable"):
            self.check_note()
        claim["text"] = "In Q3, A earned $1,608 million."
        with self.assertRaises(ValueError):
            self.check_note()

    def test_retry_or_withhold(self):
        client = Mock()
        good = ChatResponse(json.dumps(self.note), "stop", "model", "test")
        bad = replace(good, content="{}")
        client.chat.side_effect = [bad, good, bad, bad]
        first = answer(self.result, client)
        self.assertEqual((first["status"], len(first["attempts"])), ("answered", 2))
        second = answer(self.result, client)
        self.assertEqual((second["status"], second["answer"]), ("needs_review", None))
        self.assertEqual(client.chat.call_count, 4)

    def test_no_hits_gap_replay_and_output_escaping(self):
        client = Mock()
        result = answer(replace(self.result, pages=[]), client)
        self.assertEqual(result["status"], "needs_evidence")
        client.chat.assert_not_called()
        payload = {"claims": [], "evidences": [], "general_knowledge": [], "evidence_gap": "<script>missing</script>"}
        client.chat.return_value = ChatResponse(json.dumps(payload), "stop", "model", "test")
        note = answer(self.result, client)
        self.assertEqual(note["status"], "needs_evidence")
        self.assertNotIn("<script>", render_note(note, {}))
        miss = answer(self.result, ReplayClient(PROJECT_ROOT / "data/replay/system.jsonl"))
        self.assertEqual(miss["status"], "unavailable")
        self.assertFalse(miss["attempts"])

    def test_filing_choice_and_prompt_have_no_benchmark_fields(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "pages.jsonl"
            src.write_text(json.dumps({"document": self.page.document, "page_index": 34, "pdf_page": 35,
                                       "reader": "layout", "text": self.page.text}) + "\n")
            search = FilingSearch(build_page_index(src, Path(tmp)), [])
            try:
                result = search.search("What was EBIT?", self.page.document)
                self.assertEqual([p.pdf_page for p in result.pages], [35])
                data = json.loads(messages(result.question, result.pages)[1]["content"])
                self.assertEqual(set(data), {"question", "excerpts"})
                self.assertEqual(set(data["excerpts"][0]), {"excerpt", "document", "pdf_page", "text"})
                for q, filing in [("What was EBIT?", "OTHER"), (" ", None)]:
                    with self.assertRaises(ValueError):
                        search.search(q, filing)
            finally:
                search.close()
