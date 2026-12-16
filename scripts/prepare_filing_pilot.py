"""Prepare the four annotated pages for the reader pilot."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from financebench_project.data import pdf_path
from financebench_project.filing_eval import development_questions

CASES = {"financebench_id_00382", "financebench_id_01928", "financebench_id_04980", "financebench_id_00517"}
OUTPUT = Path("runs/filing-reader-comparison/pages")


def prepare(item: tuple[str, int]) -> str:
    document, page = item
    source = str(pdf_path(document))
    selection = ["-f", str(page), "-l", str(page)]
    basename = OUTPUT / f"{document}-p{page}"
    subprocess.run(
        ["pdftoppm", *selection, "-r", "240", "-png", "-singlefile", source, str(basename)],
        check=True,
    )
    subprocess.run(["pdfseparate", *selection, source, str(OUTPUT / f"{document}-p%d.pdf")], check=True)
    return basename.name


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inputs = {
        (e.doc_name, e.evidence_page_num + 1)
        for q in development_questions() if q.financebench_id in CASES
        for e in q.evidence
    }
    with ThreadPoolExecutor(4) as pool:
        for name in pool.map(prepare, sorted(inputs)):
            print(name)


if __name__ == "__main__":
    main()
