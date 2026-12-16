"""Offline page-level BM25 over the layout JSONL from Practice 3."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .filings import FilingPage
from .statements import prioritize_statements, requested_forms

# Keep company names, fiscal years, financial terms and numbers in the query.
STOP_WORDS = frozenset("""
    a an and are as at be been by did do does during for from had has have how
    if in is it its of on or that the their there these this those to was were
    what when where which who why with
""".split())


@dataclass(frozen=True)
class PageHit(FilingPage):
    rank: int
    score: float


def query_terms(question: str) -> list[str]:
    """Unique literal terms in input order. Drop possessive suffixes and other single letters."""
    tokens = re.findall(r"[^\W_]+", question.lower())
    return list(dict.fromkeys(t for t in tokens if t not in STOP_WORDS and (len(t) > 1 or t.isdigit())))


def _rows(source: Path):
    seen = set()
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            doc, page, text = row["document"], row["page_index"], row["text"]
            if row["reader"] != "layout":
                raise ValueError(f"Expected layout pages at line {line_number}")
            if (not doc or type(page) is not int or page < 0 or row["pdf_page"] != page + 1
                    or (doc, page) in seen):
                raise ValueError(f"Invalid or duplicate page at line {line_number}: {doc}, {page}")
            seen.add((doc, page))
            if text.strip():
                yield doc, page, text


def build_page_index(source: Path, cache: Path) -> Path:
    """Cache one SQLite FTS5 index per export. Publish only after a complete import."""
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"pages-v1-{digest}.sqlite"
    if target.is_file():
        return target

    with TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / target.name
        with closing(sqlite3.connect(staged)) as db, db:
            db.execute("CREATE VIRTUAL TABLE pages USING fts5(document, page_index UNINDEXED, text)")
            db.executemany("INSERT INTO pages VALUES (?, ?, ?)", _rows(source))
            # The export groups pages by filing. Row bounds avoid scanning other filings.
            db.execute("""CREATE TABLE filings AS
                          SELECT document, min(rowid) AS lo, max(rowid) AS hi, count(*) AS n
                          FROM pages GROUP BY document""")
            if not db.execute("SELECT 1 FROM filings LIMIT 1").fetchone():
                raise ValueError("The export contains no searchable pages")
            db.execute("INSERT INTO pages(pages) VALUES ('optimize')")
        staged.replace(target)
    return target


def search_pages(db: sqlite3.Connection, question: str, *, document: str | None = None,
                 top_k: int = 5, headings: dict[int, str] | None = None) -> list[PageHit]:
    """Run page BM25, optionally reserving results for explicitly requested statements.

    With a statement_index from this database, rank denotes final position and
    score remains the original BM25 score. Without it this is the S0/S1 baseline.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    terms = query_terms(question)
    if not terms:
        return []
    # Quote each token so words such as NOT and NEAR never become FTS operators.
    match = " OR ".join(f'"{term}"' for term in terms)
    sql = " FROM pages WHERE pages MATCH ?"
    params: list[str | int] = [match]
    if document is not None:
        bounds = db.execute("SELECT lo, hi FROM filings WHERE document = ?", (document,)).fetchone()
        if bounds is None:
            return []
        sql += " AND rowid BETWEEN ? AND ? AND document = ?"
        params.extend((*bounds, document))
    sql += " ORDER BY rank, rowid"
    if headings and (requested := requested_forms(question)):
        # Candidate pages may occur well below rank 20. Fetch text only for the final k.
        candidates = db.execute("SELECT rowid, rank" + sql, params)
        chosen = prioritize_statements(candidates, headings, requested, top_k)
        return [
            PageHit(*db.execute("SELECT document, page_index, text FROM pages WHERE rowid = ?",
                                (rowid,)).fetchone(), i, -score)
            for i, (rowid, score) in enumerate(chosen, 1)
        ]
    # FTS5 returns lower scores for better matches. Expose positive scores, best first.
    rows = db.execute("SELECT document, page_index, text, rank" + sql + " LIMIT ?", (*params, top_k))
    return [PageHit(doc, page, text, i, -score)
            for i, (doc, page, text, score) in enumerate(rows, 1)]
