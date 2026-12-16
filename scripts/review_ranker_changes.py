"""Replay both Qwen answers for cases where the hybrid changed complete coverage at five."""

import argparse
from contextlib import closing, nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path

from financebench_project import PROJECT_ROOT
from financebench_project.analyst import FilingSearch, SearchResult, answer, university_client
from financebench_project.filing_eval import development_questions
from financebench_project.llm import ReplayClient
from financebench_project.retrieval import build_page_index, search_pages
from financebench_project.retrieval_eval import page_metrics
from financebench_project.semantic import cached_vectors, fuse_pages, search_vectors


def run(study: Path, replay: Path | None):
    runs = PROJECT_ROOT / "runs"
    index = build_page_index(runs / "practice-03-pages.jsonl", runs / "bm25")
    questions = [q.question for q in development_questions()]
    pages, queries, _ = cached_vectors(
        index, runs / "semantic", "routerai", questions,
        json.loads((study / "settings.json").read_text())["searchable_pages"],
    )
    target = runs / datetime.now(timezone.utc).strftime("ranker-review-%Y%m%dT%H%M%S%fZ")
    target.mkdir()
    print(target.name, flush=True)
    by_case = {}
    with (study / "rankings.jsonl").open() as source:
        for record in map(json.loads, source):
            if record["scope"] == "Automatic" and record["titles"] and record["method"] in ("BM25", "BM25 + OpenAI"):
                by_case.setdefault(record["case"], {})[record["method"]] = record
    if len(by_case) != len(questions):
        raise ValueError("Expected the complete Practice 4 comparison")
    generation = nullcontext(ReplayClient(replay)) if replay else university_client(target / "calls.jsonl")
    with closing(FilingSearch.open()) as search, generation as client, (target / "notes.jsonl").open("x") as out:
        for i, (case, pair) in enumerate(by_case.items()):
            control = pair["BM25"]
            text = control["question"]
            if text != questions[i] or pair["BM25 + OpenAI"]["question"] != text:
                raise ValueError("Development questions are out of order")
            expected = list(map(tuple, control["expected"]))
            covered = {m: page_metrics(expected, list(map(tuple, r["ranked"])), 5)["all_found"]
                       for m, r in pair.items()}
            if len(set(covered.values())) == 1:
                continue
            # Selection uses dev labels. Neither retriever nor generator receives them.
            base = search.search(text)
            config = dict(document=base.choice.document, top_k=20, headings=search.headings)
            lexical = search_pages(search.db, text, **config)
            dense = search_vectors(search.db, text, pages, queries[i], **config)
            hybrid = SearchResult(text, base.choice, fuse_pages(lexical, dense, title_question=text))
            for method, result in [("BM25", base), ("BM25 + OpenAI", hybrid)]:
                keys = [[hit.document, hit.page_index] for hit in result.pages]
                if keys != pair[method]["ranked"][:5]:
                    raise ValueError("Replayed page ranking differs from the original experiment")
                outcome = answer(result, client)
                out.write(json.dumps({"case": case, "method": method, "complete": covered[method],
                                      **outcome}, ensure_ascii=False) + "\n")
                out.flush()
                print(case, method, outcome["status"], len(outcome["attempts"]), flush=True)
                if outcome["status"] == "unavailable":
                    raise RuntimeError("Missing or unavailable model response")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--live", action="store_true", help="Call university Qwen for the changed cases.")
    args = parser.parse_args()
    run(args.study, args.replay)
