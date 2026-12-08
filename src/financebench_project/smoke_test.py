"""Check notebook dependencies and read-only access: uv run python -m financebench_project.smoke_test."""
import importlib

from .data import dataset_root, evidence_frame, load_documents, load_questions, pdf_path


def main() -> None:
    for name in ("pandas", "matplotlib", "IPython", "ipykernel", "nbconvert", "ipywidgets", "jupyterlab"):
        importlib.import_module(name)
    questions = load_questions()
    documents = load_documents()
    evidence = evidence_frame(questions)
    missing = sorted({q["doc_name"] for q in questions if not pdf_path(q["doc_name"]).is_file()})
    if missing:
        raise FileNotFoundError(f"Missing PDFs: {missing}")
    print(f"Dataset: {dataset_root()}")
    print(f"Questions: {len(questions)}; document records: {len(documents)}; evidence records: {len(evidence)}")
    print("OK: notebook dependencies and source files are available")


if __name__ == "__main__":
    main()
