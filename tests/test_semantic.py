import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from financebench_project.embeddings import MODELS, cache_dir, fingerprint, normalized, page_input
from financebench_project.retrieval import PageHit
from financebench_project.semantic import cached_vectors, fuse_pages, search_vectors
from financebench_project.statements import statement_index


class SemanticTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE pages (document TEXT, page_index INTEGER, text TEXT);
            INSERT INTO pages VALUES ('A', 0, 'mention'), ('B', 0, 'other report'),
                                     ('A', 3, 'Balance sheets'), ('A', 4, 'note');
            CREATE TABLE filings AS SELECT document, min(rowid) AS lo, max(rowid) AS hi
                                    FROM pages GROUP BY document;
        """)
        self.v = normalized([[1, 1], [1, 0], [0, 1], [1, 1]], 4, 2)
        self.q = np.array([1., 0.], dtype=np.float32)

    def test_inputs(self):
        self.assertEqual(page_input("A_2023", "Cash   flow\n  100 "), "A_2023\nCash flow 100")
        self.assertFalse(self.v[2, 0])
        self.assertTrue(np.allclose(np.linalg.norm(self.v, axis=1), 1))
        for bad in ([[0, 0]], [[0, np.nan]], [[1]]):
            with self.assertRaises(ValueError):
                normalized(bad, 1, 2)

    def test_scoped_cosine_ties_and_titles(self):
        question = "What does the balance sheet show?"
        all_hits = search_vectors(self.db, question, self.v, self.q)
        self.assertEqual(all_hits[0].document, "B")
        self.assertAlmostEqual(all_hits[0].score, 1.0)
        hits = search_vectors(self.db, question, self.v, self.q, document="A")
        self.assertEqual([h.page_index for h in hits], [0, 4, 3])
        self.assertTrue(all(h.document == "A" for h in hits))
        priority = search_vectors(self.db, question, self.v, self.q, document="A",
                                  headings=statement_index(self.db), top_k=2)
        self.assertEqual([h.page_index for h in priority], [3, 0])
        self.assertEqual([h.rank for h in priority], [1, 2])
        self.assertEqual(search_vectors(self.db, question, self.v, self.q, document="C"), [])
        self.assertEqual(search_vectors(self.db, "", self.v, self.q), [])
        with self.assertRaises(ValueError):
            search_vectors(self.db, question, self.v, self.q, top_k=0)
        with self.assertRaises(ValueError):
            search_vectors(self.db, question, self.v, np.zeros(2))

    def test_fusion_agreement_tie_depth_and_title_budget(self):
        a = PageHit("A", 0, "Balance sheets", 1, 0.9)
        b = PageHit("B", 0, "Other", 1, 0.8)
        c = PageHit("C", 0, "Both", 2, 0.1)
        fused = fuse_pages([a, c], [b, c])
        self.assertEqual([h.document for h in fused], ["C", "A", "B"])
        self.assertAlmostEqual(fused[0].score, 2 / 62)
        self.assertEqual([h.rank for h in fused], [1, 2, 3])
        priority = fuse_pages([a, c], [b, c], top_k=1, title_question="Use the balance sheet")
        self.assertEqual(priority, [PageHit("A", 0, "Balance sheets", 1, 1 / 61)])
        long = [PageHit("A", i, "", i + 1, 0) for i in range(25)]
        self.assertEqual(len(fuse_pages(long, [], top_k=30)), 20)
        with self.assertRaises(ValueError):
            fuse_pages([a, a], [])

    def test_checks_export_and_ordered_questions_before_scoring(self):
        with TemporaryDirectory() as tmp:
            index, cache = Path("example.sqlite"), Path(tmp)
            qs = ["A", "B"]
            path = cache_dir(index, cache, "potion")
            path.mkdir(parents=True)
            data = {"index": index.name, "model": MODELS["potion"], "pages": 3,
                    "queries": fingerprint(qs), "dimensions": 512}
            (path / "manifest.json").write_text(json.dumps(data))
            np.save(path / "pages.npy", np.zeros((3, 512)))
            np.save(path / "queries.npy", np.zeros((2, 512)))
            self.assertEqual(cached_vectors(index, cache, "potion", qs, 3)[2], data)
            with self.assertRaises(ValueError):
                cached_vectors(index, cache, "potion", qs[::-1], 3)
            with self.assertRaises(ValueError):
                cached_vectors(index, cache, "potion", qs, 4)
