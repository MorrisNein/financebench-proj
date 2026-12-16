"""Recognize explicit statement requests and reserve one BM25 result per requested form."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from itertools import islice


FORMS = {
    "balance": r"balance sheets?|statements? of financial (?:position|condition)",
    "income": r"income statements?|statements? of (?:operations|earnings|income)|p\s*&\s*l(?: statements?)?",
    "cash": r"cash flows? statements?|statements? of cash flows?",
}
REQUESTS = {kind: re.compile(rf"\b(?:{pattern})\b", re.I) for kind, pattern in FORMS.items()}
TITLES = {
    kind: re.compile(
        rf"(?:(?:condensed|consolidated|combined|unaudited) )*(?:{pattern})(?: \((?:unaudited|continued)\))?",
        re.I,
    )
    for kind, pattern in FORMS.items()
}


def requested_forms(question: str) -> set[str]:
    """Only explicit names in the question can trigger a promotion."""
    text = " ".join(question.split())
    return {kind for kind, pattern in REQUESTS.items() if pattern.search(text)}


def page_form(text: str) -> str | None:
    """A standalone title near the top is stronger evidence than a reference in prose."""
    lines = (line for line in text.splitlines() if line.strip())
    for line in islice(lines, 8):
        title = " ".join(line.split())
        for kind, pattern in TITLES.items():
            if pattern.fullmatch(title):
                return kind
    return None


def statement_index(db: sqlite3.Connection) -> dict[int, str]:
    """Build once per page index. Row IDs are local to the same SQLite database."""
    return {rowid: kind for rowid, text in db.execute("SELECT rowid, text FROM pages")
            if (kind := page_form(text))}


def prioritize_statements(ranking: Iterable[tuple[int, float]], headings: dict[int, str],
                          requested: set[str], top_k: int) -> list[tuple[int, float]]:
    """Preserve BM25 order within reserved pages and within the remainder."""
    pending = requested.copy()
    reserved, other = [], []
    for rowid, score in ranking:
        kind = headings.get(rowid)
        if kind in pending:
            reserved.append((rowid, score))
            pending.remove(kind)
        elif len(other) < top_k:
            other.append((rowid, score))
        if len(reserved) == top_k or (not pending and len(reserved) + len(other) >= top_k):
            break
    return (reserved + other)[:top_k]
