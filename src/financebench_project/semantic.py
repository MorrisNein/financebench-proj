"""Exact page cosine and reciprocal rank fusion. No model or network access."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sqlite3

import numpy as np

from .embeddings import DIMENSIONS, MODELS, cache_dir, fingerprint
from .retrieval import PageHit
from .statements import page_form, prioritize_statements, requested_forms


def cached_vectors(index: Path, cache: Path, provider: str, questions: list[str], count: int):
    """Match the page export, encoder revision and every input question before replay."""
    folder = cache_dir(index, cache, provider)
    manifest = json.loads((folder / "manifest.json").read_text())
    width = DIMENSIONS[provider]
    expected = {"index": index.name, "model": MODELS[provider], "queries": fingerprint(questions),
                "pages": count, "dimensions": width}
    if not expected.items() <= manifest.items():
        raise ValueError(f"Different encoder, page export or questions in {folder}")
    pages = np.load(folder / "pages.npy", mmap_mode="r")
    queries = np.load(folder / "queries.npy", mmap_mode="r")
    if pages.shape != (count, width) or queries.shape != (len(questions), width):
        raise ValueError("Vector dimensions do not match the manifest")
    return pages, queries, manifest


def search_vectors(db: sqlite3.Connection, question: str, pages: np.ndarray, query: np.ndarray,
                   *, document: str | None = None, top_k: int = 5,
                   headings: dict[int, str] | None = None) -> list[PageHit]:
    """Rank unit vectors by cosine, keeping export order for ties. Never widen a filter."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if not question.strip():
        return []
    if query.shape != (pages.shape[1],) or not np.isfinite(query).all() or not query.any():
        raise ValueError("Invalid query vector")
    if document is None:
        rowids = np.arange(1, len(pages) + 1)
        subset = pages
    else:
        rowids = np.fromiter((row[0] for row in db.execute(
            "SELECT rowid FROM pages WHERE document = ? AND rowid BETWEEN "
            "(SELECT lo FROM filings WHERE document = ?) AND (SELECT hi FROM filings WHERE document = ?) "
            "ORDER BY rowid", (document, document, document))), dtype=np.int64)
        if not len(rowids):
            return []
        subset = pages[rowids - 1]
    scores = subset @ query
    order = np.argsort(-scores, kind="stable")
    requested = requested_forms(question) if headings else set()
    if not requested:
        order = order[:top_k]
    ranking = ((int(rowids[i]), float(scores[i])) for i in order)
    chosen = prioritize_statements(ranking, headings or {}, requested, top_k)
    return [PageHit(*db.execute("SELECT document, page_index, text FROM pages WHERE rowid = ?",
                                (rowid,)).fetchone(), pos, score)
            for pos, (rowid, score) in enumerate(chosen, 1)]


def fuse_pages(bm25: list[PageHit], dense: list[PageHit], *, top_k: int = 5,
               title_question: str | None = None) -> list[PageHit]:
    """Practice 4 RRF with depth 20 per input and stable, lexical-first tie breaking.

    With title priority, supply the title-aware input lists and the question.
    Reapply the same reservation to keep explicit forms in the fused page budget.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    pages, scores = {}, {}
    for hits in (bm25, dense):
        seen = set()
        for rank, hit in enumerate(hits[:20], 1):
            key = hit.document, hit.page_index
            if key in seen:
                raise ValueError("Repeated page in one input ranking")
            seen.add(key)
            pages.setdefault(key, hit)
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    ordered = sorted(scores, key=scores.get, reverse=True)
    forms = requested_forms(title_question) if title_question else set()
    headings = {i: kind for i, key in enumerate(ordered)
                if forms and (kind := page_form(pages[key].text))}
    ranking = ((i, scores[key]) for i, key in enumerate(ordered))
    chosen = prioritize_statements(ranking, headings, forms, top_k)
    return [replace(pages[ordered[i]], rank=rank, score=score)
            for rank, (i, score) in enumerate(chosen, 1)]
