"""Page extraction for FinanceBench filings."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

READERS = {"plain": [], "layout": ["-layout"]}


@dataclass(frozen=True)
class FilingPage:
    document: str
    page_index: int
    text: str

    @property
    def pdf_page(self) -> int:
        return self.page_index + 1


def read_filing(pdf: Path, reader: str = "layout") -> list[FilingPage]:
    """Keep physical page indices, including pages with an empty text layer."""
    if reader not in READERS:
        raise ValueError(f"Unknown reader: {reader}")
    result = subprocess.run(
        ["pdftotext", *READERS[reader], "-enc", "UTF-8", str(pdf.resolve()), "-"],
        check=True, capture_output=True, encoding="utf-8", timeout=120,
    )
    pages = result.stdout.split("\f")
    if pages[-1] == "":
        pages.pop()
    if not pages:
        raise ValueError(f"No pages extracted from {pdf}")
    return [FilingPage(pdf.stem, index, text.strip("\n")) for index, text in enumerate(pages)]
