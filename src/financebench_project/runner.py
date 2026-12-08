"""Run setup helpers, following practice 1."""
from pathlib import Path

from . import PROJECT_ROOT
from .llm import CallLogger


def new_logger(name: str, run_dir: Path | None = None) -> CallLogger:
    """Start a fresh calls.jsonl; calls within this run are appended as usual.

    Call once before the run, not inside the loop over records.
    Only the selected calls.jsonl is removed; other run files are untouched.
    """
    run_dir = run_dir if run_dir is not None else PROJECT_ROOT / "runs" / name
    path = run_dir / "calls.jsonl"
    path.unlink(missing_ok=True)
    return CallLogger(path)
