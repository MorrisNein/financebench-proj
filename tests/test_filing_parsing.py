import json
import subprocess
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from financebench_project.__main__ import main
from financebench_project.filings import FilingPage, read_filing


class FilingParsingTests(unittest.TestCase):
    def test_extract_keeps_blank_pages_and_passes_reader_mode(self):
        pdf = Path("ACME.pdf")
        with patch("financebench_project.filings.subprocess.run") as run:
            run.return_value.stdout = "\fNet revenue     20\n\f"
            self.assertEqual(read_filing(pdf), [
                FilingPage("ACME", 0, ""), FilingPage("ACME", 1, "Net revenue     20"),
            ])
            self.assertIn("-layout", run.call_args.args[0])
            read_filing(pdf, "plain")
            self.assertNotIn("-layout", run.call_args.args[0])

    def test_archive_export_preserves_parseable_pages_and_reports_failures(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pdfs = root / "pdfs"
            pdfs.mkdir()
            for name in ("ACME", "BROKEN"):
                (pdfs / f"{name}.pdf").touch()

            def read(pdf, reader):
                if pdf.stem == "BROKEN":
                    raise subprocess.CalledProcessError(1, ["pdftotext"], stderr="Unreadable PDF")
                return [FilingPage(pdf.stem, 0, ""), FilingPage(pdf.stem, 1, "Revenue       20")]

            output = root / "pages.jsonl"
            argv = ["financebench_project", "parse", "--root", str(root), "--output", str(output)]
            stdout = StringIO()
            with (patch("sys.argv", argv), patch("financebench_project.__main__.read_filing", side_effect=read),
                  redirect_stdout(stdout)):
                self.assertEqual(main(), 1)
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["blank_pages"], 1)
            self.assertEqual(report["failed_documents"][0]["document"], "BROKEN")
            self.assertEqual(json.loads(output.read_text().splitlines()[1]), {
                "document": "ACME", "page_index": 1, "pdf_page": 2, "text": "Revenue       20", "reader": "layout",
            })
