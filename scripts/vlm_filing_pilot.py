"""Transcribe the prepared public filing pages using the university VLM."""

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from financebench_project.config import get_profile
from financebench_project.llm import CallLogger, LLMClient

ROOT = Path("runs/filing-reader-comparison")
PROMPT = (
    "Transcribe this single financial filing page in English in reading order. "
    "Copy the original labels, values, parentheses and signs. Preserve table headers, reporting periods, "
    "units, and rows using Markdown tables. Repeat group headings as needed to identify each column. "
    "Mark unreadable text [illegible]. Return only the transcription, without interpretation."
)


def transcribe(client: LLMClient, path: Path) -> dict:
    image = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    messages = [{"role": "user", "content": [
        {"type": "text", "text": PROMPT},
        {"type": "image_url", "image_url": {"url": image}},
    ]}]
    response = client.chat(messages, meta={"operation": "page transcription", "source": path.stem})
    return {
        "source": path.stem, "reader": "vlm", "backend": response.resolved_model or response.model,
        "text": response.content, "seconds": response.latency_s,
        "finish_reason": response.finish_reason, "error": response.error,
    }


def main() -> None:
    images = sorted((ROOT / "pages").glob("*.png"))
    if not images:
        raise FileNotFoundError("Run prepare_filing_pilot.py first")
    profile = replace(get_profile("university-qwen4"), max_tokens=5000, timeout_s=90)
    with (LLMClient(profile, logger=CallLogger(ROOT / "vlm-calls.jsonl")) as client,
          ThreadPoolExecutor(2) as pool, (ROOT / "vlm.jsonl").open("w", encoding="utf-8") as stream):
        for result in pool.map(lambda path: transcribe(client, path), images):
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(result["source"], result["finish_reason"], result["error"], flush=True)


if __name__ == "__main__":
    main()
