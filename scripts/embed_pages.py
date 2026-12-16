"""Explicit one-time build for Practice 4. Never called by the notebook."""

import argparse
import base64
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from time import perf_counter, sleep

import httpx
import numpy as np

from financebench_project import PROJECT_ROOT
from financebench_project.embeddings import (
    DIMENSIONS, MODELS, POTION_REV, ROUTER_MODEL, cache_dir, fingerprint, normalized, page_input,
)
from financebench_project.filing_eval import development_questions
from financebench_project.retrieval import build_page_index

RUNS = PROJECT_ROOT / "runs"
CACHE = RUNS / "semantic"
# Reserve at a higher price than the verified pilot rate, including uncertain requests.
RATE_CEILING = 2.50
BATCH_CAP = 192
TOKEN_CAP = 175_000


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def batches(db, tokenizer):
    start, group, tokens = 1, [], 0
    for rowid, doc, text in db.execute("SELECT rowid, document, text FROM pages ORDER BY rowid"):
        if rowid != start + len(group):
            raise ValueError("Page row IDs must be contiguous and one-based")
        item = page_input(doc, text)
        n = len(tokenizer.encode_ordinary(item)) if tokenizer else 0
        if n > 8191:
            raise ValueError(f"Page row {rowid} exceeds the token limit")
        if len(group) == BATCH_CAP or tokens + n > TOKEN_CAP:
            yield start, group, tokens
            start, group, tokens = rowid, [], 0
        group.append(item)
        tokens += n
    if group:
        yield start, group, tokens


class Router:
    def __init__(self, path, budget):
        from dotenv import dotenv_values
        import tiktoken

        if not (0 < budget <= 100):
            raise ValueError("Specify an explicit positive --max-rub up to 100 for this experiment.")
        self.budget = budget
        self.path = path
        self.ledger = path / "requests.jsonl"
        self.reserved = sum(json.loads(line)["reserve_rub"] for line in
                            (self.ledger.read_text().splitlines() if self.ledger.exists() else []))
        key = os.getenv("ROUTERAI_API_KEY") or dotenv_values(PROJECT_ROOT / ".env", interpolate=False).get("ROUTERAI_API_KEY")
        if not key:
            raise ValueError("Missing ROUTERAI_API_KEY")
        self.client = httpx.Client(base_url="https://routerai.ru/api/v1/",
                                   headers={"Authorization": "Bearer " + key.strip()}, timeout=120)
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CACHE / "tokenizer"))
        self.tokenizer = tiktoken.encoding_for_model("text-embedding-3-small")

    def reserve(self, name, tokens):
        amount = tokens * RATE_CEILING / 1e6
        if self.reserved + amount > self.budget:
            raise RuntimeError("Cost limit reached. Completed batches are reusable.")
        with self.ledger.open("a") as out:
            out.write(json.dumps({"batch": name, "tokens": tokens, "reserve_rub": amount}) + "\n")
        self.reserved += amount

    def request(self, name, texts, tokens):
        # The 100 dev questions may already have been embedded in the price check.
        pilot = CACHE / "routerai-pilot"
        if name == "queries" and (pilot / "pilot.json").exists():
            info = json.loads((pilot / "pilot.json").read_text())
            if info["request_model"] == ROUTER_MODEL and info["questions"] == texts:
                self.reserve(name, tokens)
                return np.load(pilot / "questions.npy"), info["generation_id"], info["usage"]["prompt_tokens"]
        self.reserve(name, tokens)
        result = self.client.post("embeddings", json={"model": ROUTER_MODEL, "input": texts,
                                                     "encoding_format": "base64"})
        if result.status_code != 200:
            raise RuntimeError(f"Embedding HTTP {result.status_code} on {name}. No automatic retry.")
        body = result.json()
        if body["model"].removeprefix("openai/") != ROUTER_MODEL.split("/")[1]:
            raise ValueError("Unexpected embedding model")
        items = sorted(body["data"], key=lambda x: x["index"])
        if [x["index"] for x in items] != list(range(len(texts))):
            raise ValueError("Embedding response did not cover the batch exactly once")
        vectors = [np.frombuffer(base64.b64decode(x["embedding"], validate=True), dtype="<f4") for x in items]
        return vectors, result.headers.get("x-generation-id") or body.get("id"), body["usage"]["prompt_tokens"]

    def receipt(self, generation):
        if not generation:
            return None
        for delay in (0, 0.6, 1.5):
            sleep(delay)
            try:
                response = self.client.get("generation", params={"id": generation}, timeout=10)
                if response.is_success:
                    return float(response.json()["data"]["total_cost"])
            except (httpx.HTTPError, KeyError, TypeError, ValueError):
                continue
        return None


def build(index, provider, budget):
    folder = cache_dir(index, CACHE, provider)
    folder.mkdir(parents=True, exist_ok=True)
    questions = [q.question for q in development_questions()]
    width = DIMENSIONS[provider]
    if (folder / "manifest.json").is_file():
        print(f"Already built: {folder}")
        return
    router = Router(folder, budget) if provider == "routerai" else None
    if not router:
        from model2vec import StaticModel
        model_dir = CACHE / f"potion-{POTION_REV}"
        if not (model_dir / "model.safetensors").is_file():
            raise FileNotFoundError("Fetch the pinned Potion model first. See README.")
        model = StaticModel.from_pretrained(model_dir, force_download=False)
    tok = router.tokenizer if router else None
    costs = []
    started = perf_counter()

    def encode(name, texts, tokens):
        meta_path = folder / f"{name}.json"
        data_path = folder / f"{name}.npy"
        digest = fingerprint(texts)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta["digest"] != digest or not data_path.exists():
                raise ValueError(f"Inconsistent cache at {meta_path}")
        else:
            before = perf_counter()
            if router:
                vectors, generation, used = router.request(name, texts, tokens)
            else:
                vectors = model.encode(texts, max_length=None, normalize=True)
                generation, used = None, 0
            values = normalized(vectors, len(texts), width)
            np.save(data_path, values)
            meta = {"digest": digest, "count": len(texts), "tokens": used, "generation": generation,
                    "seconds": perf_counter() - before, "rub": None if router else 0}
            save_json(meta_path, meta)
        if router:
            if meta["tokens"] != tokens:
                raise RuntimeError("Unexpected token count. Check model and billing.")
            if meta["rub"] is None:
                meta["rub"] = router.receipt(meta["generation"])
                save_json(meta_path, meta)
            if meta["rub"] is None or meta["rub"] > RATE_CEILING * tokens / 1e6:
                raise RuntimeError("Unverified or increased price. Stopping before another paid call.")
        costs.append(meta)
        return np.load(data_path, mmap_mode="r")

    query_count = sum(len(tok.encode_ordinary(q)) for q in questions) if tok else 0
    encode("queries", questions, query_count)
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        count = db.execute("SELECT sum(n) FROM filings").fetchone()[0]
        matrix = np.lib.format.open_memmap(folder / "pages.tmp", mode="w+", dtype="float32", shape=(count, width))
        for i, (start, texts, tokens) in enumerate(batches(db, tok), 1):
            end = start - 1 + len(texts)
            matrix[start - 1:end] = encode(f"batch-{start:06}", texts, tokens)
            if i == 1 or i % 10 == 0 or end == count:
                print(f"{provider} {end}/{count} · {sum(c['rub'] for c in costs):.4f} RUB · {perf_counter()-started:.1f}s", flush=True)
        if end != count:
            raise ValueError("Incomplete export")
        matrix.flush()
        del matrix
    (folder / "pages.tmp").replace(folder / "pages.npy")
    manifest = {"model": MODELS[provider], "index": index.name, "pages": count, "dimensions": width,
                "queries": fingerprint(questions), "batches": len(costs) - 1,
                "tokens": sum(c["tokens"] for c in costs), "rub": sum(c["rub"] for c in costs),
                "encoding_seconds": sum(c["seconds"] for c in costs),
                "reserved_rub": router.reserved if router else 0}
    save_json(folder / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=MODELS, required=True)
    parser.add_argument("--max-rub", type=float, default=0.0, help="Explicit cap for a paid build")
    args = parser.parse_args()
    idx = build_page_index(RUNS / "practice-03-pages.jsonl", RUNS / "bm25")
    build(idx, args.provider, args.max_rub)
