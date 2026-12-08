"""Read-only access to the original FinanceBench files. No cleaning or splitting."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from . import PROJECT_ROOT
from .jsonl import read_json_records


def dataset_root(root: str | Path | None = None) -> Path:
    """Explicit path > FINANCEBENCH_ROOT in environment/.env > sibling checkout.

    Relative paths are resolved from the project root, independently of notebook cwd.
    """
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    path = Path(root if root is not None else os.environ.get("FINANCEBENCH_ROOT", "../financebench")).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def load_questions(root: str | Path | None = None) -> list[dict[str, Any]]:
    return list(read_json_records(dataset_root(root) / "data/financebench_open_source.jsonl"))


def load_documents(root: str | Path | None = None) -> list[dict[str, Any]]:
    return list(read_json_records(dataset_root(root) / "data/financebench_document_information.jsonl"))


def load_results(run_name: str, root: str | Path | None = None) -> list[dict[str, Any]]:
    """Load a named results/*.jsonl file, e.g. gpt-4_singleStore.jsonl."""
    if Path(run_name).name != run_name or not run_name.endswith(".jsonl"):
        raise ValueError("run_name must be a JSONL filename, not a path")
    return list(read_json_records(dataset_root(root) / "results" / run_name))


def evidence_frame(questions: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per evidence item; preserve its original fields and list position."""
    rows = []
    for question in questions:
        for index, evidence in enumerate(question["evidence"]):
            rows.append({"financebench_id": question["financebench_id"],
                         "evidence_index": index, **evidence})
    return pd.DataFrame(rows, columns=["financebench_id", "evidence_index", "evidence_text",
                                      "doc_name", "evidence_page_num", "evidence_text_full_page"])


def pdf_path(doc_name: str, root: str | Path | None = None) -> Path:
    """Return the original PDF path; page indices in evidence are zero-based."""
    if Path(doc_name).name != doc_name or doc_name in (".", ".."):
        raise ValueError("doc_name must be a document identifier, not a path")
    return dataset_root(root) / "pdfs" / f"{doc_name}.pdf"


def file_inventory(root: str | Path | None = None) -> pd.DataFrame:
    """List original data, PDF and result files without reading their contents."""
    base = dataset_root(root)
    rows = [{"path": str(path.relative_to(base)), "kind": folder,
             "size_bytes": path.stat().st_size}
            for folder in ("data", "pdfs", "results")
            for path in sorted((base / folder).iterdir()) if path.is_file()]
    return pd.DataFrame(rows, columns=["path", "kind", "size_bytes"])
