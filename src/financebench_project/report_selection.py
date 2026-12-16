"""Choose a filing from the document catalogue using only words in the question."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import FinanceBenchDocument


@dataclass(frozen=True)
class ReportChoice:
    company: str | None
    year: int | None
    document: str | None
    reason: str


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def select_report(question: str, catalogue: list[FinanceBenchDocument]) -> ReportChoice:
    """Match one named issuer and its latest mentioned year, otherwise leave search open."""
    text = " " + _words(question) + " "
    companies = {d.company for d in catalogue}
    matches = {c for c in companies if f" {_words(c).removesuffix(' corporation')} " in text}
    if len(matches) != 1:
        return ReportChoice(None, None, None, "issuer unresolved")
    company = matches.pop()

    years = [int(y) for y in re.findall(r"(?<!\d)20\d{2}(?!\d)", question)]
    years.extend(2000 + int(y) for y in re.findall(r"\bfy\s*(\d{2})(?!\d)", question, re.I))
    if not years:
        return ReportChoice(company, None, None, "year missing")
    year = max(years)
    reports = [d for d in catalogue if d.company == company and d.doc_period == year]

    # Respect explicit forms. In an annual FY question prefer the 10-K.
    form = re.search(r"\b(10|8)[ -]?([kq])\b", question, re.I)
    quarter = re.search(r"q([1-4])(?!\d)|\b(first|second|third|fourth) quarter\b", question, re.I)
    if form:
        kind = (form[1] + form[2]).lower()
    elif quarter:
        kind = "10q"
    elif re.search(r"\bfy\s*\d|\bannual report\b", question, re.I):
        kind = "10k"
    else:
        kind = None
    if kind:
        reports = [d for d in reports if d.doc_type.lower().split("_")[0] == kind]
    if quarter and kind == "10q":
        number = quarter[1] or str("first second third fourth".split().index(quarter[2].lower()) + 1)
        reports = [d for d in reports if f"Q{number}" in d.doc_name.upper()]
    ids = {d.doc_name for d in reports}
    if len(ids) != 1:
        return ReportChoice(company, year, None, "no match" if not ids else "ambiguous")
    return ReportChoice(company, year, ids.pop(), kind or "unique company and year")
