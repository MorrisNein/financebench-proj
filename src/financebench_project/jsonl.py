"""Read JSONL, including objects reformatted over multiple lines (as in practice 1)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


def read_json_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Preserve values, nulls and record order; reject non-object records."""
    text = Path(path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    offset = 0
    while offset < len(text):
        if text[offset].isspace():
            offset += 1
            continue
        try:
            record, offset = decoder.raw_decode(text, offset)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON at line {exc.lineno}: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}: expected a JSON object, got {type(record).__name__}")
        yield record
