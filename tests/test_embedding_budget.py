"""Cost controls with synthetic data. No network or local credentials required."""

import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts.embed_pages import Router, batches


class BudgetTests(unittest.TestCase):
    def test_persistent_reservation_before_request(self):
        # Stand in for a provider and tokenizer. The optional encoder extra is not needed.
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"ROUTERAI_API_KEY": "test"}), \
                patch.dict("sys.modules", {"tiktoken": Mock()}), patch("scripts.embed_pages.httpx.Client") as http:
            path = Path(tmp)
            for invalid in [0, -1, 101, float("nan")]:
                with self.assertRaises(ValueError):
                    Router(path, invalid)
            router = Router(path, 1)
            http.return_value.post.return_value.status_code = 429
            with self.assertRaises(RuntimeError):
                router.request("first", ["test"], 300_000)
            self.assertAlmostEqual(json.loads(router.ledger.read_text())["reserve_rub"], 0.75)
            resumed = Router(path, 1)
            with self.assertRaisesRegex(RuntimeError, "limit reached"):
                resumed.request("next", ["test"], 110_000)
            self.assertEqual(http.return_value.post.call_count, 1)

    def test_empty_and_oversize_or_noncontiguous_pages(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE pages (document TEXT, text TEXT)")
        tok = Mock()
        tok.encode_ordinary.return_value = range(8192)
        self.assertEqual(list(batches(db, tok)), [])
        db.execute("INSERT INTO pages VALUES ('A','long')")
        with self.assertRaisesRegex(ValueError, "token limit"):
            list(batches(db, tok))
        db.execute("INSERT INTO pages(rowid,document,text) VALUES (3,'B','more')")
        with self.assertRaisesRegex(ValueError, "contiguous"):
            list(batches(db, None))

    def test_batch_boundary_preserves_all_rows(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE pages (document TEXT, text TEXT)")
        db.executemany("INSERT INTO pages VALUES (?,?)", [("A", str(i)) for i in range(50)])
        tok = Mock()
        tok.encode_ordinary.return_value = range(8000)
        parts = list(batches(db, tok))
        self.assertEqual([start for start, _, _ in parts], [1, 22, 43])
        self.assertEqual([n for _, _, n in parts], [168000, 168000, 64000])
        self.assertEqual([t for _, rows, _ in parts for t in rows], ["A\n" + str(i) for i in range(50)])
