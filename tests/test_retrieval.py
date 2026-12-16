import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from financebench_project.report_selection import select_report
from financebench_project.retrieval import build_page_index, query_terms, search_pages
from financebench_project.retrieval_eval import page_metrics
from financebench_project.schema import FinanceBenchDocument
from financebench_project.statements import page_form, requested_forms, statement_index


def page(doc, index, text):
    return {"document": doc, "page_index": index, "pdf_page": index + 1,
            "reader": "layout", "text": text}


class BM25Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.source = self.directory / "pages.jsonl"

    def index(self, *rows):
        self.source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return build_page_index(self.source, self.directory)

    def test_scoped_search_filters_before_limit_and_preserves_page_offsets(self):
        index = self.index(
            page("A", 0, "inventory turnover"),
            page("B", 0, "\n "),
            page("B", 1, "inventory       13"),
            page("A", 1, "inventory turnover"),
        )
        with closing(sqlite3.connect(index)) as db:
            hits = search_pages(db, "inventory turnover")
            self.assertEqual([(h.document, h.page_index) for h in hits], [("A", 0), ("A", 1), ("B", 1)])
            self.assertEqual([h.rank for h in hits], [1, 2, 3])
            self.assertGreater(hits[0].score, hits[2].score)
            selected = search_pages(db, "inventory turnover", document="B", top_k=1)
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0].pdf_page, 2)
            self.assertEqual(selected[0].text, "inventory       13")
            self.assertEqual(selected[0].score, hits[2].score)
            self.assertEqual(search_pages(db, "inventory", document="Missing"), [])

    def test_literal_terms_and_empty_queries(self):
        self.assertEqual(query_terms("What is 3M's FY2022 EBITDA, EBITDA?"), ["3m", "fy2022", "ebitda"])
        index = self.index(page("PEP_2021", 0, "capital spending"))
        with closing(sqlite3.connect(index)) as db:
            self.assertEqual(search_pages(db, "the ???"), [])
            self.assertEqual(search_pages(db, "unknown"), [])
            self.assertEqual(len(search_pages(db, 'NEAR("capital") NOT :*')), 1)
            self.assertEqual(len(search_pages(db, "PEP")), 1)
            with self.assertRaises(ValueError):
                search_pages(db, "capital", top_k=0)

    def test_cache_depends_on_export_and_a_bad_import_is_never_published(self):
        row = page("A", 0, "revenue")
        first = self.index(row)
        self.assertEqual(first, self.index(row))
        self.assertNotEqual(first, self.index(page("A", 0, "profit")))
        for invalid in [[row, row], [dict(row, pdf_page=0)], [dict(row, reader="plain")], [page("B", 0, "")]]:
            with self.assertRaises(ValueError):
                self.index(*invalid)
        self.assertEqual(len(list(self.directory.glob("*.sqlite"))), 2)

    def test_explicit_forms_and_standalone_titles(self):
        self.assertEqual(requested_forms("Use the P&L statement and statement of financial position."),
                         {"income", "balance"})
        self.assertEqual(requested_forms("Did cash flow rise?"), set())
        self.assertEqual(page_form("Contents\n Condensed CONSOLIDATED  Statements of Cash Flows (unaudited)"),
                         "cash")
        self.assertEqual(page_form("CONSOLIDATED STATEMENTS OF OPERATIONS"), "income")
        self.assertIsNone(page_form("See consolidated balance sheets for details."))
        self.assertIsNone(page_form("Contents\n" * 8 + "Balance sheets"))

    def test_reserve_one_per_form_before_cutoff_within_selected_filing(self):
        index = self.index(
            page("B", 0, "Income statement\nnet income"),
            page("A", 0, "Income statement and balance sheet: " * 8),
            page("A", 1, "Consolidated statements of operations\nnet income"),
            page("A", 2, "Consolidated balance sheets\nassets"),
            page("A", 3, "Balance sheets\n" + "details " * 20),
        )
        question = "Use the income statement and balance sheet for net income"
        with closing(sqlite3.connect(index)) as db:
            headings = statement_index(db)
            standard = search_pages(db, question, document="A")
            changed = search_pages(db, question, document="A", headings=headings, top_k=3)
            self.assertEqual(standard[0].page_index, 0)
            self.assertEqual({h.page_index for h in changed[:2]}, {1, 2})
            self.assertEqual(changed[2].page_index, 0)
            self.assertEqual([h.rank for h in changed], [1, 2, 3])
            self.assertTrue(all(h.document == "A" for h in changed))
            self.assertEqual(search_pages(db, question, document="A", headings=headings, top_k=1), changed[:1])

    def test_no_requested_or_matching_form_preserves_baseline(self):
        index = self.index(page("A", 0, "Income statements\nrevenue"),
                           page("A", 1, "See balance sheet in report"))
        with closing(sqlite3.connect(index)) as db:
            headings = statement_index(db)
            for question in ("revenue", "balance sheet", "P&L"):
                self.assertEqual(search_pages(db, question, headings=headings), search_pages(db, question))


class ReportSelectionTests(unittest.TestCase):
    def setUp(self):
        self.catalogue = [
            FinanceBenchDocument(doc_name=name, company="Acme Corporation", gics_sector="Other",
                                 doc_type=kind, doc_period=year, doc_link="local")
            for name, kind, year in [
                ("ACME_2021_10K", "10k", 2021), ("ACME_2022_10K", "10k", 2022),
                ("ACME_2022Q1_10Q", "10q", 2022), ("ACME_2022Q2_10Q", "10q", 2022),
            ]
        ]

    def test_select_latest_explicit_period_and_respect_quarter(self):
        annual = select_report("Acme's growth from FY21 to FY22?", self.catalogue)
        quarterly = select_report("Acme Q2 of FY2022?", self.catalogue)
        self.assertEqual(annual.document, "ACME_2022_10K")
        self.assertEqual(quarterly.document, "ACME_2022Q2_10Q")
        self.assertEqual(select_report("Acme 2022 10-K", self.catalogue).document, annual.document)

    def test_ambiguous_or_missing_metadata_leaves_search_open(self):
        for question in ("Acme in 2022?", "Acme sales?", "Sales for FY2022?", "Acme Q3 FY2022?",
                         "Superacme FY2022?", "Acme in FY2009?"):
            self.assertIsNone(select_report(question, self.catalogue).document, question)


class PageMetricsTests(unittest.TestCase):
    def test_repeated_annotations_and_hits_use_distinct_document_page_pairs(self):
        expected = [("A", 0), ("A", 0), ("A", 1)]
        ranked = [("B", 0), ("A", 1), ("A", 1), ("A", 0)]
        self.assertEqual(page_metrics(expected, ranked, 1),
                         {"hit": False, "recall": 0.0, "all_found": False, "rr": 0.0})
        self.assertEqual(page_metrics(expected, ranked, 2),
                         {"hit": True, "recall": 0.5, "all_found": False, "rr": 0.5})
        self.assertEqual(page_metrics(expected, ranked, 3),
                         {"hit": True, "recall": 1.0, "all_found": True, "rr": 0.5})

    def test_no_result_and_no_annotation_are_different(self):
        self.assertFalse(page_metrics([("A", 0)], [], 5)["hit"])
        with self.assertRaises(ValueError):
            page_metrics([], [], 5)
        with self.assertRaises(ValueError):
            page_metrics([("A", 0)], [], 0)
