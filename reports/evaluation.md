# FinanceBench filing assistant evaluation

16 December 2026

**How can we verify that an answer is both financially correct and supported by a filing?** We first tested the output contract and the evaluation procedure on supplied evidence. Then we compared generation methods, added extraction and search, and reviewed the resulting prototype.

With supplied excerpts, the calculation prompt passed both criteria on **43 of 50 held-out questions**. Starting from the question alone, the prototype passed **8 of 12 development cases**. The different samples, inputs and review procedures rule out estimating a retrieval penalty from these two numbers.

## User, decision and alternatives

A financial analyst decides whether a company-specific claim has enough support to use in an analysis. A keyword search leaves the analyst to choose the right statement, year and calculation. A formula library works once the inputs and definitions are known. The assistant uses a language model to interpret the question, identify relevant rows and explain its reasoning. Code controls the search, checks the citations and recomputes proposed expressions. The analyst reviews the PDF before using the result.

The [system notebook](../notebooks/system.ipynb) uses a fixed workflow with two tools.

| Tool | Contract | Limits |
|---|---|---|
| Catalogue and page search | `FilingSearch.search(question, document=None)` returns a filing decision and up to five ranked pages with document IDs and PDF page numbers. | Read-only SQLite search. An analyst can provide an explicit filing. Unresolved catalogue matches fall back to the full archive. |
| Arithmetic | `calculate(expression, decimals, quotes)` checks the expression and quoted operand magnitudes with permitted scale conversions, then recomputes the rounded result. | Restricted decimal operations. An exact calculation can still use the wrong year, sign, units or financial definition. |

The [answer schema](../src/financebench_project/analyst.py) separates claims, quotations, general knowledge and an evidence gap. Application checks test quote continuity after whitespace normalization, claim links and specified arithmetic. A failed validation permits one correction. The workflow never changes an external record. Tool choice is fixed to keep each result auditable. Agent-directed retrieval remains a proposed comparison.

## Data and measurement

The public FinanceBench sample contains 150 labeled questions. The split preserves question type and reasoning needs across 100 development and 50 held-out questions. The development cases informed the design, including the 12 used in this pilot. The 50-question generation evaluation used supplied benchmark excerpts. No full-system score on those 50 questions is available.

| Test | Cases | Success criterion | Result |
|---|---:|---|---:|
| Generation with reference excerpts | 50 held out | Correct and supported, calculation prompt | 43/50 |
| BM25 with catalogue selection and title priority | 100 development | Every annotated document-page pair present in the top five | 51/100 |
| Question-only system | 12 from development | Correct answer supported by its cited filing | 8/12 |

## Practice 1. Can the application read the answer?

Both versions requested an answer, an explanation and evidence IDs. The first asked for JSON in the prompt. The second specified the schema through the API, checked completion and source IDs, and allowed up to two retries with feedback. Both ran on the same 100 development questions with supplied evidence.

| Model | Prompt only, valid | Schema and checks, valid | Calls, first / second | Median time, first / second |
|---|---:|---:|---:|---:|
| Qwen4 | 100/100 | 100/100 | 100 / 100 | 0.66 / 0.68 s |
| Meno Lite | 91/100 | 99/100 | 100 / 102 | 1.38 / 1.53 s |

The second Meno Lite configuration already had 99 valid outputs on attempt one. Both retries failed on the same remaining item. The design combines several changes, so attribution to any single one would be unwarranted. On Activision case 02987, Meno Lite returned a schema-valid 1.61 despite selecting the right operands for 24.26. The demonstration later revisits this case with Qwen4 and a separate calculator. Changing both components prevents a causal comparison.

[Practice 1 notebook](../notebooks/1_structured_extraction.ipynb) · [Validity and timing](../runs/meno-lite-notebook-v2-20261214T213959178013Z/model_comparison.csv)

## Practice 2. What makes a claim verifiable?

**Correctness** asks whether the answer resolves the financial question. **Support** asks whether the cited evidence warrants the claim, including the period, unit and calculation. A joint pass requires both. The research workflow uses two different evaluation roles.

- The operational judge checks the claims against linked quotations and can request one revision. Each claim identifies its own sources. The model generating the answer and the operational judge do not see the reference answer during normal generation.
- The outcome auditor receives the finished candidates under randomized labels. It evaluates correctness against the reference and checks support separately. This audit is model-based. The 12-case pilot uses a separate Codex review.

**Pfizer 00302.** A correct increase in net property, plant and equipment from $13,745 million to $14,882 million was difficult to verify from a row alone. The revision added the period headers and units. The financial conclusion stayed the same. [First citation](../runs/financebench-judge-repair-full-dev-20261215/initial/calls.jsonl#L6) · [Revised citation](../runs/financebench-judge-repair-full-dev-20261215/revisions/calls.jsonl#L5)

### Checking the judge against the benchmark

In a separate diagnostic, the judge received each development question, the complete reference answer as an ordinary candidate and all annotated excerpts. It accepted **84 of 100 references**. Review of the 16 rejections identified three groups.

| Rejections | Finding | Example |
|---:|---|---|
| 8 | Four missing premises, three excerpts supporting narrower claims and one unresolved fiscal period | [Boeing 00464](../runs/financebench-claim-judge-reference-dev-20261215/calls.jsonl#L12). The excerpt describes airline cycles and leaves the link to Boeing unstated. |
| 6 | Four rounding errors and two incorrect metric choices by the judge | [AES 10420](../runs/financebench-claim-judge-reference-dev-20261215/calls.jsonl#L100). The judge used consolidated loss of $505 million where the question required the $546 million loss attributable to AES. |
| 2 | A calculation convention or disputed reference required further interpretation | PayPal and Pfizer. |

The 84% measures acceptance of references. Independent review of accepted cases and deliberately incorrect candidates would be needed to estimate judge errors in both directions. The review motivated separate labeling of independently checkable background facts. Company figures, reporting periods, events and causal claims still need sources.

A targeted change to the rubric clarified units and statement attribution. Agreement with expected judgments rose from 14/18 to 16/18 on repeated claims from four inputs. One improvement failed to repeat consistently. This small calibration exercise does not establish accuracy on unseen cases. [Calibration experiment](../runs/financebench-judge-text-source-units-dev-20261215/experiment.json) · [Practice 2 notebook](../notebooks/2_evaluation.ipynb)

### Which workflows justified a holdout test?

The first blinded comparison scored 600 answers from two models and three workflows on the same 100 development questions. The revision workflow checks a structured draft and can request one correction.

| Workflow | Qwen4 joint passes | Median time | Meno Lite joint passes | Median time |
|---|---:|---:|---:|---:|
| Direct JSON | 71/100 | 3.58 s | 32/100 | 3.53 s |
| Draft, then JSON | 70/100 | 5.92 s | 30/100 | 5.11 s |
| Review and revise | 74/100 | 16.47 s | 26/100 | 18.63 s |

Against the shared draft, revision corrected five cases and lost one for Qwen4. For Meno Lite it corrected five and lost nine. The additional latency motivated a cheaper alternative, asking the generator to check calculations in its initial response. A subsequent common blind comparison of Qwen4 outputs scored direct JSON at 73/100, the calculation prompt at 78/100 and review at 75/100. These results belong to a separate audit. We froze the three configurations before opening the held-out questions.

[Development summary](../runs/financebench-architecture-comparison-dev-20261215/summary.csv) · [Paired cases](../runs/financebench-architecture-comparison-dev-20261215/paired-comparisons.csv) · [Final development comparison](../runs/financebench-qwen4-final-blind-comparison-dev-20261215/scores.csv)

### Generation with supplied evidence on 50 held-out questions

A blind audit scored the three frozen Qwen4 workflows on identical inputs.

| Method | Correct | Supported | Both | 95% Wilson interval for both | Median time | Mean tokens | University cost |
|---|---:|---:|---:|---:|---:|---:|---|
| Direct JSON | 40 | 46 | 37/50 | 60–84% | 3.71 s | 2,049.5 | Unpriced |
| JSON with a calculation check | 45 | 47 | 43/50 | 74–93% | 3.85 s | 2,219.4 | Unpriced |
| Review and revise | 44 | 44 | 38/50 | 63–86% | 14.15 s | 8,065.7 | Unpriced |

Relative to direct JSON, the calculation prompt gained seven cases and lost one (two-sided exact McNemar p = 0.0703). The observed gain needs confirmation on more questions. This prompt asked the model to check its calculation. The notebook's external calculator is a later component.

[Practice 2](../notebooks/2_evaluation.ipynb) · [Archived summary](../runs/financebench-qwen4-frozen-holdout-20261215/summary.csv) · [Paired comparisons](../runs/financebench-qwen4-frozen-holdout-20261215/paired-comparisons.csv)

**Sensitivity to the auditor.** On Nike 04080 and Corning 10130, the revision used operands established by earlier cited claims. The auditor rejected the derived results for lacking repeated citations. Accepting both would raise the revision score from 38 to 40 out of 50. The primary table retains the original decisions. [Nike](../runs/financebench-qwen4-frozen-holdout-20261215/blind-audit/calls.jsonl#L41) · [Corning](../runs/financebench-qwen4-frozen-holdout-20261215/blind-audit/calls.jsonl#L45)

### Can a lexical baseline do the job?

A separate two-method audit on the same 50 questions compared a TF-IDF passage selector with the saved Qwen4 calculation-prompt outputs. Both had access to the supplied excerpts. The baseline made no generation calls and returned no passage four times.

| Method | Correct | Supported | Both |
|---|---:|---:|---:|
| TF-IDF passage selection | 2 | 35 | 2/50 |
| Qwen4 with calculation check | 44 | 50 | 44/50 |

A copied passage can contain supported facts while failing to answer a comparison or calculation question. The same Qwen4 answers received **43/50 in the primary three-way audit** and 44/50 in this paired audit. The one-case difference reflects a change in scoring across audits. We retain both observations. TF-IDF here selects a response from supplied excerpts. The later BM25 experiment searches an archive for pages.

[Lexical control and paired outcomes](../runs/financebench-lexical-baseline-holdout-20261215/scores.csv)

## Practices 3 and 4. Can the system find its own evidence?

Poppler read 366 of 368 filings and produced 53,901 pages, of which 53,686 were nonempty. Two damaged Intel PDFs failed. Preserving layout increased contiguous reference spans from 21 to 41 out of 121. Mean signed-number recall was 99.8% with both extractors across 115 eligible reference items. This checks whether values survived extraction. It cannot verify their association with a year or column.

The archive-wide lexical baseline retrieved all annotated pages on 14/100 questions. The company, year and form rule matched the reference filing 65 times, selected a different filing four times and used archive search 31 times. A separate control supplied the reference filing and reached 61/100 with title priority. The implemented rule looks for relevant statement names in the first eight nonempty lines. This is a project-specific heuristic inspired by Practice 4. The threshold has not been optimized.

| Same automatic catalogue rule | Top 5, standard | Top 5, titles first | Top 10, titles first |
|---|---:|---:|---:|
| BM25 | 26 | 51 | 53 |
| Potion | 23 | 45 | 50 |
| BM25 + Potion | 26 | 50 | 55 |
| OpenAI | 38 | 53 | 64 |
| BM25 + OpenAI | 34 | 54 | 59 |

Counts are complete retrievals out of 100. Reciprocal rank fusion used 20 results from each method and a rank constant of 60. The OpenAI hybrid gained three complete sets and lost none compared with BM25 when both prioritized headings (exact paired p = 0.25). Alternative pages already supported MGM and Johnson & Johnson. Only JPMorgan went from a request for evidence to a substantive answer in the targeted replay. The validators were revised on those examples. This limited comparison cannot establish an answer-quality gain in the full population.

The demonstration keeps local BM25 with statement priority. The separate RouterAI embedding study used 38,066,306 tokens for the archive and queries, costing ₽82.50. It used OpenAI text-embedding-3-small, while the local dense comparator used Potion retrieval 32M. The question-only pilot made no RouterAI calls.

[Practice 3](../notebooks/3_document_parsing.ipynb) · [Practice 4](../notebooks/4_rag.ipynb) · [Ranker summary](../runs/bm25-dev-20261216T165043665762Z/ranker-summary.csv) · [Cost records](../runs/bm25-dev-20261216T165043665762Z/embedding-settings.json)

## Question-only development pilot

The [runner](../scripts/evaluate_system.py) samples four IDs per question type, sorted before sampling with seed 20261216. It records the sample before generation. Only question text enters the workflow. The scorer sees reference pages after each response. The university Qwen4 profile used temperature 0, thinking disabled, a 5,000-token output limit and at most one correction. Search timing starts after opening the index.

Codex compared the final answers with FinanceBench and the cited filing pages. A pass requires the requested fact or calculation, the right period and units and sufficient source support. A more precise value earns credit if it rounds to the reference. Equivalent evidence is acceptable. Withheld drafts and requests for additional evidence receive no credit on these answerable benchmark cases. Independent human review is pending. The 12 cases are too few and too exposed during development to support a production accuracy estimate.

| Retrieval outcome | Cases | Correct with support | Incorrect answer | Requested evidence | Withheld |
|---|---:|---:|---:|---:|---:|
| All annotated pages present | 6 | 5 | 1 | 0 | 0 |
| At least one missing | 6 | 3 | 1 | 1 | 1 |
| Total | 12 | 8 | 2 | 1 | 1 |

**Validity and resource use.** All 15 returned drafts fit the schema. Nine questions passed application checks on attempt one and two more passed after a retry, including one request for evidence. The system delivered ten substantive answers. Live median latency was 1.55 seconds per question, maximum 4.37 seconds. Total time across the 12 requests was 24.92 seconds, including 24.43 seconds in model calls. The endpoint reported 77,966 input and 6,565 output tokens without a monetary price. Unknown cost must not be reported as zero.

**Case review.** Each ID links to the first recorded model call for that case. IDs are the numeric suffix of `financebench_id_`. Page numbers are one-based PDF positions. The first four cases are domain questions (2/4), the next four are metrics (3/4) and the last four are novel questions (3/4).

| ID | All pages in top 5 | Decision | Evidence and rationale |
|---|---|---|---|
| [00438](../data/replay/system-pilot.jsonl#L1) | No | Evidence requested | Adobe FY2022. The retrieved pages missed p. 54. Operating margin fell from about 36.8% to 34.6%. |
| [01254](../data/replay/system-pilot.jsonl#L3) | No | Pass | MGM FY2022. The annual report confirms four quarterly payments of $0.0025 per share on p. 47 and $0.01 for the year on p. 64. The reference cites p. 32. |
| [00723](../data/replay/system-pilot.jsonl#L4) | No | Withheld | The AMEX alias did not resolve to a single filing. Two drafts failed quote checks. The intended American Express report cites p. 96. |
| [01346](../data/replay/system-pilot.jsonl#L6) | No | Pass | Corning p. 77 gives 20.2% in 2021 and 22.9% in 2022, up 2.7 percentage points. The reference uses rounded rates on p. 24. |
| [09724](../data/replay/system-pilot.jsonl#L7) | Yes | Pass | Coca-Cola FY2021 p. 62. Cost of goods sold divided by revenue is 15,357 / 38,655 = 39.73%. |
| [08286](../data/replay/system-pilot.jsonl#L8) | Yes | Pass | Amazon FY2019 p. 38 reports $11,588 million of net income. |
| [03882](../data/replay/system-pilot.jsonl#L9) | Yes | Pass | Amcor FY2020 p. 50 shows $1,615.9 million in net trade receivables, rounding to $1,616 million. |
| [04458](../data/replay/system-pilot.jsonl#L10) | Yes | Incorrect | Netflix FY2015 pp. 40 and 42. The benchmark adds 62,283 to 305,826 and divides by 6,779,511, giving 5.4%. The model included streaming and DVD amortization as well, yielding 56.83%. The arithmetic check passed. |
| [00382](../data/replay/system-pilot.jsonl#L11) | No | Pass | MGM FY2022 annual report p. 41 confirms that Las Vegas Strip Resorts led at $3,142,308 thousand. The reference cites the earnings release p. 13. |
| [01936](../data/replay/system-pilot.jsonl#L12) | Yes | Pass | Amcor FY2023 Q2 p. 15 explains the restructuring provision. Employee costs account for $81 million of the $93 million liability. |
| [02416](../data/replay/system-pilot.jsonl#L14) | No | Incorrect | Pfizer. The question omits a year. Qwen mixed earlier filings and gave Pharmacia, King and Hospira. The intended 2021 report pp. 70–71 lists Trillium, Array and Therachon. |
| [01474](../data/replay/system-pilot.jsonl#L15) | Yes | Pass | PepsiCo Q1 FY2023 release p. 1 attributes the guidance increase to a strong start and resilient business. Guidance rose from 6% to 8% for organic revenue growth and 8% to 9% for core constant currency EPS growth. |

[Live notes](../runs/system-pilot-20261216T170340Z/notes.jsonl) · [Offline replication](../runs/system-pilot-20261216T170505Z/notes.jsonl) · [Saved calls](../data/replay/system-pilot.jsonl) · [Reviewed cases](system-pilot.jsonl)

## Reproduction and limits

Follow the [README](../README.md) to install the pinned environment and export the page archive. From the project root, run the following command.

```bash
uv run --locked python scripts/evaluate_system.py --replay data/replay/system-pilot.jsonl
```

Replay repeats local catalogue selection, page ranking and validation. It resolves model calls by request hash. It cannot reproduce network latency or independently verify the semantic labels. The saved pilot reproduces the choices, ordered sources, answers, statuses and arithmetic on all 12 cases. Use `--live` instead of `--replay ...` only with the university endpoint configured. A changed answer requires a new review. The Practice 2 notebook also depends on the earlier archived run directories.

## Course coverage and remaining work

| Area | Current evidence | Remaining work |
|---|---|---|
| User and structured output | Analyst's decision, alternatives, schema and measured validity | Broader audit of accepted claims |
| Evaluation | 150 public examples, three generation variants, calibration check and error analysis | Wider independent judge validation and a paired full-system comparison |
| Documents | Real PDFs, file and page identifiers, extraction checks | General section metadata and recovery for the two unreadable filings |
| Search | Separate retrieval and answer scores, PDF citations, one demonstrated request for missing evidence | Labeled missing-evidence cases and an estimate of unnecessary refusals |
| Tools and autonomy | Two read-only tool contracts and a fixed workflow | Practice 5's agent comparison remains an optional experiment. Test one extra search and count both recoveries and regressions. |
| LLMOps | Pinned environment, replay, model traces, timing and token counts | Confirm a clean install, ensure archived runs are available and obtain university pricing if published |
| Safety and security | Untrusted document instructions, limited calculator, quote validation and output escaping | No formal threat model, labeled adversarial set or before-and-after attack measurements. Measure success on attacks and accuracy on matched clean cases. |
| Defense and delivery | Slide deck, notebook and offline HTML replay | Record a backup video, verify lecturer access and confirm contributor credits in the README |

Local links under `runs/` refer to archived experiments in the working copy. These directories are ignored by Git. The saved pilot calls and reviewed case file are separate from that cache.
