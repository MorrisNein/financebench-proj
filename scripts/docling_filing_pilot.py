"""Parse the prepared one-page PDFs with the Docling layout and table pipeline."""

import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

ROOT = Path("runs/filing-reader-comparison")


def main() -> None:
    sources = sorted((ROOT / "pages").glob("*.pdf"))
    if not sources:
        raise FileNotFoundError("Run prepare_filing_pilot.py first")
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    backend = f'Docling {version("docling")}; OCR disabled; default TableFormer'
    with (ROOT / "docling.jsonl").open("w", encoding="utf-8") as stream:
        for source in sources:
            start = perf_counter()
            result = converter.convert(source)
            if result.status != ConversionStatus.SUCCESS or len(result.document.pages) != 1:
                raise RuntimeError(f"Conversion failed for {source}: {result.status} {result.errors}")
            document = result.document
            row = {
                "source": source.stem, "reader": "docling", "backend": backend,
                "text": document.export_to_markdown(),
                "tables": [table.data.model_dump(mode="json") for table in document.tables],
                "seconds": perf_counter() - start,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(source.name, len(row["tables"]), round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
