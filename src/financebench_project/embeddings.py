"""Inputs and validation shared by the optional embedding builder and offline search."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

POTION_REV = "6fc8051fab2a1e0ee76689cf08c853792ac285e7"
ROUTER_MODEL = "openai/text-embedding-3-small"
MODELS = {"potion": f"minishlab/potion-retrieval-32M@{POTION_REV}", "routerai": ROUTER_MODEL}
DIMENSIONS = {"potion": 512, "routerai": 1536}


def page_input(document: str, text: str) -> str:
    return document + "\n" + " ".join(text.split())


def fingerprint(texts: list[str]) -> str:
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def cache_dir(index: Path, cache: Path, provider: str) -> Path:
    version = hashlib.sha256(MODELS[provider].encode()).hexdigest()[:12]
    return cache / index.stem / f"{provider}-{version}-v1"


def normalized(vectors, count: int, width: int) -> np.ndarray:
    rows = np.asarray(vectors, dtype=np.float32)
    if rows.shape != (count, width) or not np.isfinite(rows).all():
        raise ValueError(f"Invalid vectors, expected {count} rows of width {width}")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not (norms > 0).all():
        raise ValueError("Empty embedding")
    return rows / norms
