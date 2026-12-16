"""Fixed, stratified end-to-end development pilot for the filing analyst."""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

from financebench_project import PROJECT_ROOT
from financebench_project.analyst import Answer, FilingSearch, answer, university_client
from financebench_project.filing_eval import development_questions
from financebench_project.llm import ReplayClient
from financebench_project.retrieval_eval import page_metrics

SEED = 20261216


def sample_questions():
    dev = development_questions()
    rng = random.Random(SEED)
    sample = []
    for kind in sorted({q.question_type for q in dev}):
        rows = sorted((q for q in dev if q.question_type == kind), key=lambda q: q.financebench_id)
        sample.extend(rng.sample(rows, 4))
    return sample


def summarize(rows, reviewed=None):
    """Only reuse the recorded assessment for the exact reviewed responses."""
    attempts = [a for row in rows for a in row["attempts"]]
    summary = {
        "questions": len(rows),
        "complete_top_5": sum(r["retrieval"]["all_found"] for r in rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "calls": len(attempts),
        "retried_questions": sum(len(r["attempts"]) > 1 for r in rows),
        "median_seconds_this_run": round(median(r["elapsed_seconds"] for r in rows), 4),
    }
    if reviewed is None:
        return summary
    fields = ("case", "type", "question", "choice", "sources", "answer", "arithmetic",
              "status", "gold_pages", "retrieval")
    if len(reviewed) != len(rows) or any(
        any(row[key] != old[key] for key in fields)
        or [a["hash"] for a in row["attempts"]] != [a["hash"] for a in old["attempts"]]
        for row, old in zip(rows, reviewed)
    ):
        summary["review"] = "Outcomes or inputs changed. A new review is required."
        return summary
    passes = [r for r in reviewed if r["review"]["correct_and_supported"]]
    summary["recorded_review"] = {
        "reviewer": "Codex",
        "correct_and_supported": len(passes),
        "passes_with_complete_retrieval": sum(r["retrieval"]["all_found"] for r in passes),
        "original_live_median_seconds": round(median(r["elapsed_seconds"] for r in reviewed), 4),
    }
    return summary


def run_pilot(replay: Path | None):
    folder = PROJECT_ROOT / "runs" / datetime.now(timezone.utc).strftime("system-pilot-%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    print(folder.name, flush=True)
    cases = sample_questions()
    assert len({q.financebench_id for q in cases}) == 12
    manifest = {"seed": SEED, "split": "dev", "per_type": 4,
                "inputs": [{"case": q.financebench_id, "question": q.question, "type": q.question_type}
                           for q in cases], "mode": "replay" if replay else "live"}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Selected", [q.financebench_id[-5:] for q in cases], flush=True)
    generation = nullcontext(ReplayClient(replay)) if replay else university_client(folder/'calls.jsonl')
    with closing(FilingSearch.open()) as search, generation as client, (folder/'notes.jsonl').open('x') as out:
        for i, q in enumerate(cases, 1):
            start = perf_counter()
            result = search.search(q.question)
            found = perf_counter()
            note = answer(result, client)
            end = perf_counter()
            # Reference metadata only enters after the final response.
            keys = [(p.document, p.page_index) for p in result.pages]
            gold = sorted({(e.doc_name, e.evidence_page_num) for e in q.evidence})
            row = {"case": q.financebench_id, "type": q.question_type, **note,
                   "gold_pages": gold, "retrieval": page_metrics(gold, keys, 5),
                   "search_seconds": round(found-start, 4), "elapsed_seconds": round(end-start, 4)}
            if note["answer"] is not None:
                Answer.model_validate(note["answer"])
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(i, q.financebench_id, note["status"], len(note["attempts"]), flush=True)
            if note["status"] == "unavailable":
                raise RuntimeError("University service unavailable or replay request differs")
    # Read labels only after both retrieval and answer generation are complete.
    rows = [json.loads(line) for line in (folder / "notes.jsonl").read_text().splitlines()]
    reviews = PROJECT_ROOT / "reports" / "system-pilot.jsonl"
    saved = None
    if replay is not None and reviews.is_file():
        saved = [json.loads(line) for line in reviews.read_text().splitlines()]
    summary = {"mode": manifest["mode"], **summarize(rows, saved)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run_pilot(args.replay)
