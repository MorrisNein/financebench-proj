"""Export parsed FinanceBench filing pages as JSONL."""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import dataset_root, pdf_path
from .filings import READERS, read_filing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    parse = commands.add_parser("parse", help="Extract text from original PDF pages")
    parse.add_argument("--root", type=Path)
    parse.add_argument("--document", help="Parse only this FinanceBench filing ID")
    parse.add_argument("--reader", choices=READERS, default="layout")
    parse.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    args = parser.parse_args()

    files = ([pdf_path(args.document, args.root)] if args.document is not None
             else sorted((dataset_root(args.root) / "pdfs").glob("*.pdf")))
    if not files:
        parser.error("No FinanceBench PDFs found")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {"documents": 0, "pages": 0, "blank_pages": 0, "failed_documents": []}
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / args.output.name
        with staged.open("w", encoding="utf-8") as stream:
            for pdf in files:
                try:
                    pages = read_filing(pdf, args.reader)
                except subprocess.CalledProcessError as error:
                    summary["failed_documents"].append({"document": pdf.stem, "error": error.stderr.strip()})
                    continue
                except (subprocess.TimeoutExpired, ValueError) as error:
                    summary["failed_documents"].append({"document": pdf.stem, "error": str(error)})
                    continue
                for page in pages:
                    row = {**asdict(page), "pdf_page": page.pdf_page, "reader": args.reader}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                summary["documents"] += 1
                summary["pages"] += len(pages)
                summary["blank_pages"] += sum(not page.text.strip() for page in pages)
        if summary["documents"]:
            staged.replace(args.output)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary["failed_documents"]))


if __name__ == "__main__":
    raise SystemExit(main())
