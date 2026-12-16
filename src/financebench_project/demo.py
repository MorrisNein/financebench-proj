"""Static, offline presentation of a checked analyst note. Model output is always escaped."""

import base64
from html import escape
import subprocess
from urllib.parse import urlsplit

from .data import pdf_path


STYLE = """
.fb-report{font:16px/1.53 system-ui,sans-serif;color:#142C41;background:#fff;margin:auto;max-width:950px}
.fb-report *{box-sizing:border-box}
.fb-report h1,.fb-report h2,.fb-report h3{line-height:1.24;font-weight:650;color:#102C42;letter-spacing:-.02em}
.fb-report h1{font-size:34px;margin:12px 0 16px}
.fb-report h2{font-size:22px;margin:12px 0 16px}
.fb-report h3{font-size:17px;margin:24px 0 8px}
.fb-report p{margin:8px 0 13px}
.fb-report a{color:#006C66;text-underline-offset:3px}
.fb-report section,.fb-report header{padding:22px 4%;border-bottom:1px solid #D0DFE2}
.fb-report .fb-tag{color:#14685E;letter-spacing:.08em;font-weight:700;font-size:12px;text-transform:uppercase}
.fb-report .fb-sub{font-size:13px;color:#496175;overflow-wrap:anywhere}
.fb-report .fb-claim{border-left:3px solid #008375;padding:5px 14px;margin:14px 0}
.fb-report .fb-claim a{font-size:13px;margin-left:9px;white-space:nowrap}
.fb-report .fb-gap{background:#FFF4DA;padding:14px;color:#73471B;margin:14px 0}
.fb-report .fb-source{padding:12px 16px;margin:10px 0;border:1px solid #D6E4E6;border-radius:6px;overflow-wrap:anywhere}
.fb-report .fb-source:target{border-color:#138B7B;background:#F0FBF8}
.fb-report .fb-quote{font:14px/1.5 ui-monospace,monospace;white-space:pre-wrap;margin:8px 0;overflow-wrap:anywhere}
.fb-report details{padding:8px 0}
.fb-report summary{cursor:pointer;color:#006C66;font-weight:600}
.fb-report img{width:100%;height:auto;max-width:100%;border:1px solid #D0DFE2;margin-top:12px}
.fb-report nav{display:flex;flex-wrap:wrap;gap:8px 25px;margin:16px 0}
.fb-report code{color:#174D5D;background:#EFF6F7;font-size:14px;padding:3px 6px;overflow-wrap:anywhere}
@media print{.fb-report section{break-before:page}.fb-report nav{display:none}}
"""


def page_image(doc: str, page: int) -> str:
    """Embed a physical PDF page so it remains inspectable with the network disconnected."""
    try:
        result = subprocess.run(
            ["pdftoppm", "-png", "-singlefile", "-scale-to", "1550",
             "-f", str(page), "-l", str(page), str(pdf_path(doc))],
            capture_output=True, check=True, timeout=20,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return "<p>Original PDF preview unavailable. Check the dataset and Poppler.</p>"
    encoded = base64.b64encode(result.stdout).decode("ascii")
    return f'<img alt="{escape(doc)} · PDF page {page}" src="data:image/png;base64,{encoded}">'


def render_note(result: dict, links: dict[str, str], position: int = 1) -> str:
    row, sources = result["answer"], result["sources"]
    choice = result["choice"]
    anchor = f"case-{position}"
    status = {"answered": "Answer", "needs_evidence": "More evidence needed",
              "needs_review": "Review needed", "unavailable": "Model unavailable"}[result["status"]]
    report = choice["document"] or "All indexed filings"
    html = [f'<section id="{anchor}"><div class="fb-tag">{position:02} &nbsp; / &nbsp; {status}</div>',
            f'<h2>{escape(result["question"])}</h2>',
            f'<p class="fb-sub">{escape(report)} · {escape(choice["reason"])} · {len(sources)} pages retrieved</p>']
    if result["reason"]:
        html.append(f'<div class="fb-gap">{escape(result["reason"])}</div>')
    if row:
        checked = {c["claim"]: c for c in result["arithmetic"]}
        for number, claim in enumerate(row["claims"], 1):
            cites = "".join(f'<a href="#{anchor}-s{i}">[{i}] p. {sources[i-1]["pdf_page"]}</a>'
                            for i in claim["excerpt_ids"])
            facts = "".join(f' <small>[Background {i}]</small>' for i in claim["general_knowledge_ids"])
            html.append(f'<div class="fb-claim">{escape(claim["text"])}{cites}{facts}</div>')
            if number in checked:
                calc = checked[number]
                html.append(f'<p class="fb-sub">Recomputed &nbsp; <code>{escape(calc["expression"])} = {escape(calc["result"])}</code></p>')
        for i, fact in enumerate(row["general_knowledge"], 1):
            html.append(f'<p class="fb-sub">Background {i} · {escape(fact)}</p>')
        if row["evidences"]:
            html.append("<h3>Quoted evidence</h3>")
        for source in sources:
            i, doc, page = source["excerpt"], source["document"], source["pdf_page"]
            quotes = [x["quote"] for x in row["evidences"] if x["excerpt_id"] == i]
            if not quotes:
                continue
            html.append(f'<div class="fb-source" id="{anchor}-s{i}"><b>[{i}] {escape(doc)} · PDF p. {page}</b>')
            for quote in quotes:
                html.append(f'<div class="fb-quote">{escape(quote)}</div>')
            html.append(f"<details><summary>Inspect PDF page {page} offline</summary>{page_image(doc, page)}</details>")
            url = links.get(doc, "")
            if urlsplit(url).scheme == "https":
                html.append(f'<a class="fb-sub" target="_blank" rel="noopener noreferrer" href="{escape(url.split("#")[0])}#page={page}">Open original filing online</a>')
            html.append("</div>")
    html.append("<details><summary>Inspect search results and model calls</summary>")
    for s in sources:
        html.append(f'<div class="fb-sub">[{s["excerpt"]}] {escape(s["document"])} · p. {s["pdf_page"]} · BM25 {s["score"]:.2f}</div>')
    for i, a in enumerate(result["attempts"], 1):
        mode = "Saved call" if a["replay"] else "Live call"
        cost = "cost unreported" if a["cost_usd"] is None else f'USD {a["cost_usd"]:.6f}'
        html.append(f'<p class="fb-sub">{mode} {i} · {a["seconds"]:.3f} s · {a["input_tokens"]:,} input and '
                    f'{a["output_tokens"]:,} output tokens · {cost} · {escape(a["hash"])}</p>')
        if a.get("error"):
            html.append(f'<div class="fb-sub">{escape(a["error"])}</div>')
    html.append("</details></section>")
    return "".join(html)


def report_html(notes: list[tuple[str, str]]) -> str:
    nav = "".join(f'<a href="#case-{i}">{escape(name)}</a>' for i, (name, _) in enumerate(notes, 1))
    body = "".join(html for _, html in notes)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FinanceBench · Filing analyst</title><style>body{{margin:0}}{STYLE}</style></head>
<body><main class="fb-report"><header><div class="fb-tag">FinanceBench &nbsp; / &nbsp; Offline demonstration</div>
<h1>What do the filings support?</h1>
<p>Four saved Qwen responses to three development questions. The last two use the same question with different filings.</p>
<nav>{nav}</nav><p class="fb-sub">BM25 with statement priority · Five pages per question · Quote matching ignores repeated whitespace.
Arithmetic checks cannot verify the choice of column. Expand a source to inspect the original PDF page.</p>
</header>{body}</main></body></html>"""
