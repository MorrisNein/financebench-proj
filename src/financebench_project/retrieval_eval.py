"""Retrieval scoring on unique (document, zero-based page) pairs."""

from __future__ import annotations

from collections.abc import Sequence

PageKey = tuple[str, int]


def page_metrics(expected: Sequence[PageKey], ranked: Sequence[PageKey], k: int) -> dict:
    """Score one question at k distinct pages. An unanswerable question needs a refusal metric."""
    if k < 1:
        raise ValueError("k must be positive")
    gold = set(expected)
    if not gold:
        raise ValueError("Page retrieval metrics require at least one annotated page")
    top = list(dict.fromkeys(ranked))[:k]
    found = gold.intersection(top)
    first = next((i for i, key in enumerate(top, 1) if key in gold), None)
    return {
        "hit": bool(found),
        "recall": len(found) / len(gold),
        "all_found": gold == found,
        "rr": 1 / first if first else 0.0,
    }
