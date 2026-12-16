# FinanceBench: данные и обвязка моделей

Подход практик 1 и 2: `uv`, устанавливаемый пакет в `src/`, закреплённые версии,
логика чтения и вызовов отдельно от ноутбуков. Методика и эксперименты остаются за вами.

## Запуск

Python 3.11–3.13 и uv. Из корня `financebench-proj`:

```bash
uv sync --extra notebook
uv run python -m financebench_project.smoke_test
uv run jupyter lab notebooks/
```

В Jupyter выберите Python из `.venv` проекта (в VS Code: Select Kernel → Python Environments).
Отдельная глобальная регистрация kernel не нужна.

По умолчанию данные читаются из соседнего `../financebench`. Для другого расположения
скопируйте `.env.example` в `.env` и задайте `FINANCEBENCH_ROOT`.
Относительные пути считаются от корня проекта, а не от текущей папки ноутбука.
Загрузка данных не вызывает модели и не требует API-ключей.

## Заготовка для ваших ячеек

```python
import pandas as pd
from financebench_project.data import (
    dataset_root, load_questions, load_documents, evidence_frame,
    file_inventory, load_results, pdf_path,
)

questions_raw = load_questions()  # исходные словари, включая вложенный evidence
questions = pd.DataFrame(questions_raw)
documents = pd.DataFrame(load_documents())
evidence = evidence_frame(questions_raw)
inventory = file_inventory()

questions.head()
# questions_raw[0]  # исходная запись без изменения структуры
# evidence.query("financebench_id == 'financebench_id_03029'")
# pdf_path(questions_raw[0]["doc_name"])
# results = pd.DataFrame(load_results("gpt-4_singleStore.jsonl"))
```

Загрузчики не очищают, не дедуплицируют и не объединяют данные, не создают split.
`answer` остаётся исходной строкой, JSON null — None в исходных словарях.
Pandas может выбирать собственные типы при создании DataFrame.
`evidence_frame` добавляет ID вопроса и позицию доказательства, сохраняя исходные поля.
Номера `evidence_page_num` начинаются с нуля.

Перед merge по `doc_name` проверьте дубликаты в каталоге документов;
для ожидаемой связи многие-к-одному используйте `validate="many_to_one"`.
Исходные PDF не парсятся этими утилитами; `pdf_path` возвращает путь к файлу.

## Phase 1: OpenRouter

Файл `.env` уже подготовлен и исключён из Git. Впишите `OPENROUTER_API_KEY`
и `OPENROUTER_MODEL` (точный ID из каталога OpenRouter). Шаблон — `.env.example`.
Переменные окружения имеют приоритет; `.env` читается только из корня проекта.
После изменения ключа перезапустите kernel.

```bash
uv sync --extra notebook
uv run python -m financebench_project.check_config  # без сети
uv run python -m unittest discover -s tests        # без сети, mock API
uv run jupyter lab notebooks/1_model_setup.ipynb
```

Ноутбук не вызывает API при Run All: пример вызова оставлен закомментированным.
`models.toml` хранит профили и параметры без ключей; добавляйте профили для своих моделей.
`response_format` и OpenRouter-параметры через `extra_body` передаются явно;
их поддержку определяет выбранная модель. Промпты, evidence-контекст, split,
оценка и запуск по набору данных не заданы.

Основа `config.py` и `llm.py` перенесена из практики 1 и адаптирована:
клиент OpenAI SDK, `ChatResponse`, `CallLogger`, `ReplayClient`.
Клиент закрывается через `with make_client(...) as client`.
По умолчанию сетевых повторов нет; при необходимости задайте
`LLMClient(profile, logger, max_network_retries=2)` явно.
Ошибка API возвращается в `response.error`; проверяйте `response.ok`,
`finish_reason` и содержимое перед дальнейшей обработкой.

`new_logger("my-run")` из `financebench_project.runner` очищает прежний
`runs/my-run/calls.jsonl` перед прогоном, как в практике 1. Вызывайте его один раз
перед циклом: внутри прогона `CallLogger` дописывает вызовы. Повторное выполнение
ячейки создания логгера очищает журнал. Для сохранения отдельного эксперимента
задайте другое имя. Папка `runs/` исключена из Git. Сохраняются сообщения, полный формат
ответа, параметры, meta, ответ, ошибки, токены, reasoning, задержка, ID ответа
и фактическая модель. `cost_usd` берётся из `usage.cost`, при отсутствии — `None`.
Настройки цен из практики не используются для подстановки нулевой стоимости.
См. [документацию учёта OpenRouter](https://openrouter.ai/docs/cookbook/administration/usage-accounting).

Replay использует модель, сообщения, формат ответа и сохранённые параметры.
При нескольких вариантах параметров в одном файле используйте отдельные файлы:
интерфейс replay выбирает первый совпадающий вариант. Изменённый запрос и
исчерпание ответов дают `ReplayMiss`; платного fallback нет.

## Университетский API через изолированный VPN

Добавлен профиль `university`. Подготовка, запуск и остановка описаны в
[cluster-tutorial/vpn/README.md](../cluster-tutorial/vpn/README.md).
VPN запускается отдельно; используйте `make_client("university", logger=logger)`.

## Research and demo

The [evaluation report](reports/evaluation.md) starts with [Practice 1](notebooks/1_structured_extraction.ipynb) and [Practice 2](notebooks/2_evaluation.ipynb). The study separates schema validity, financial correctness and citation support, checks the judge on reference answers, and compares answer workflows before testing PDF search. The [notebook demo](notebooks/system.ipynb) shows how the assistant searches filings and cites the pages supporting its answers.

## Practice 2 report

From the project root, use the notebook dependencies above and replay the report from the saved traces in `runs/`:

```bash
uv run --extra notebook jupyter nbconvert --execute --to html --output-dir runs --output practice-02-report notebooks/2_evaluation.ipynb
```

The default notebook settings replay the saved calls without model credentials. Use the original FinanceBench checkout and the archived run directories listed in the notebook. The report includes the paired development and holdout comparisons, the lexical control, and trace links for representative errors.

## Practice 3 · Parsing filings

Install Poppler (`poppler-utils` on Debian/Ubuntu) for `pdftotext`. Run from `financebench-proj`:

```bash
uv run python -m financebench_project parse --document PEPSICO_2021_10K --output runs/pepsico-pages.jsonl
uv run --extra notebook jupyter lab notebooks/3_document_parsing.ipynb
```

Omit `--document` to parse the archive. Use `--reader plain` for Poppler's default reading order or `--reader layout` (the default) to preserve horizontal spacing. The export writes one JSONL record per physical page, including empty pages, with its document ID, zero-based `page_index`, one-based `pdf_page`, reader mode and text. The command summarizes unreadable files and exits with status 1 if any file failed. A partial export remains available when at least one filing was parsed.

The [offline notebook](notebooks/3_document_parsing.ipynb) compares the two modes on annotated pages from the 100 FinanceBench development questions. It saves per-evidence extraction scores and document timings. The notebook measures the PDF text layer. Image-only pages require OCR.

Set `FINANCEBENCH_REPLAY_RUN` to a previous run directory containing `reading.jsonl` and `timings.csv` to replay the parsing comparison.

### Reader pilot

The notebook also reads saved outputs from a four-page pilot. Prepare the annotated source pages with `uv run python scripts/prepare_filing_pilot.py`. The script saves original one-page PDFs and 240 DPI PNGs. Run Docling 2.140.0 in an environment with PyTorch using `python scripts/docling_filing_pilot.py`. It processes the one-page PDFs with OCR disabled and saves Markdown and structured table data.

Run Tesseract 5.5 with English data on each PNG using `tesseract PAGE.png PAGE.ocr -l eng --psm 6`. The input and output basenames must be in `runs/filing-reader-comparison/pages/`. To reproduce the VLM transcriptions, configure the university profile and run `uv run python scripts/vlm_filing_pilot.py`. The notebook reads the saved outputs without making model calls.

## Filing analyst · live and offline demonstration

Open [system.ipynb](notebooks/system.ipynb) to ask a question or inspect the four recorded examples. Run from the project root with the FinanceBench checkout and Poppler installed. Use the full layout export described in Practice 4. The first run builds the local SQLite page index.

```bash
uv sync --extra notebook
uv run --extra notebook jupyter lab notebooks/system.ipynb
```

**Offline.** Run all cells with `LIVE = False`. The unmodified examples use the [saved calls](data/replay/system.jsonl). Each request must match the retrieved pages, prompt and schema. A replay miss stops generation. The final cell writes `runs/system-demo.html`, a standalone presentation of the four responses with embedded PDF previews. Open it in a browser before the defense. These examples use no RouterAI calls or external embedding cache.

**Live.** Start the university tunnel, configure `university-qwen4` locally and set `LIVE = True` in the input cell. Set `QUESTION` to an English question. Use `FILING = None` for automatic selection or supply an indexed document ID. Rerun the input, search and answer cells. Results and any live calls are saved in `runs/analyst-*/`. Model latency and token usage are in each trace. An absent provider price is reported as unknown.

The [assistant](src/financebench_project/analyst.py) uses a read-only catalogue and page search followed by a structured Qwen response. A restricted decimal calculator rechecks proposed arithmetic against quoted operand magnitudes with common scale factors allowed. Quote checks ignore repeated whitespace. An unanswered question prompts for evidence. A failed validation gets one retry, then the answer is withheld. The checks cannot establish whether the model chose the right column, unit or financial interpretation. A reviewer can inspect cited PDF pages before using the result.

### End-to-end development pilot

The [evaluation report](reports/evaluation.md) separates generation with supplied evidence, archive search and the question-only pilot. The [12 reviewed cases](reports/system-pilot.jsonl) include the original live timings, reference answers and case-level decisions.

Once the full Practice 4 page export is available, replay the fixed sample of four questions per type from the project root.

```bash
uv run --locked python scripts/evaluate_system.py --replay data/replay/system-pilot.jsonl
```

The runner samples the development split with seed 20261216. It records the sample and outcomes under `runs/system-pilot-*/`. It only uses reference pages to score retrieval after answering. Replaying local search and the saved Qwen requests needs no model credentials. Original review labels apply only to the same answers and sources. To collect new responses with the university profile configured, replace `--replay data/replay/system-pilot.jsonl` with `--live` and review the new answers separately.

## Practice 4 · BM25, statement titles and report selection

The [retrieval notebook](notebooks/4_rag.ipynb) runs offline with SQLite FTS5. It compares searching the whole archive (S0) with searching a report selected by the analyst (S1). Sections 7–10 diagnose missing pages and compare both scopes with automatic report selection, with and without statement-title priority. All variants use the same 100 development questions. The example query cell accepts a question and an optional filing ID.

If `runs/practice-03-pages.jsonl` is missing, first export the full corpus with Poppler from the project root.

```bash
uv run python -m financebench_project parse --reader layout --output runs/practice-03-pages.jsonl
```

In the original archive Poppler skips two damaged Intel filings and exits with status 1. Check the printed summary before continuing. The reference export contains 53,901 pages from 366 filings, including 215 blank pages.

Open the notebook and run all cells, or generate the HTML report directly.

```bash
uv run --extra notebook jupyter nbconvert --execute --to html --ExecutePreprocessor.timeout=300 --output-dir runs --output practice-04-bm25 notebooks/4_rag.ipynb
```

Each run saves rankings, timings, paired results, question slices and figures under `runs/bm25-dev-*/`. The index in `runs/bm25/` is reused when the page export is unchanged. The optional historical comparison runs only when the old rankings are available.

Start with `scope-summary.csv` for the six conditions at five and ten pages. Inspect `report-choice.csv` for automatic selections and fallbacks, `catalogue-retrieval.jsonl` for their ranked pages and `scope-comparison.png` for the top-five chart. The automatic condition uses only the question and indexed catalogue metadata. The supplied-report condition gets the annotated filing ID before search. These experiments score retrieval and make no model calls.

### Optional embedding comparison

Sections 11–12 replay complete vector caches under `runs/semantic/` without making network calls. Both encoders use the original question and the document ID followed by the whitespace-normalized text of each nonblank page. The notebook ranks by exact cosine similarity, then combines each encoder with BM25 using reciprocal rank fusion. Compare the automatic condition at five first. The archive and supplied-filing conditions are controls. The 50 holdout questions stay outside the experiment.

To prepare the CPU model, download the pinned [Potion weights](https://huggingface.co/minishlab/potion-retrieval-32M) once. Run the following from the project root after preparing the page export.

```bash
revision=6fc8051fab2a1e0ee76689cf08c853792ac285e7
uvx --from huggingface-hub hf download minishlab/potion-retrieval-32M \
  README.md config.json tokenizer.json model.safetensors \
  --revision "$revision" --local-dir "runs/semantic/potion-$revision"
RAYON_NUM_THREADS=2 uv run --extra semantic python scripts/embed_pages.py --provider potion
```

The optional **paid** builder sends page inputs and the 100 development questions to [RouterAI](https://routerai.ru/models/openai/text-embedding-3-small). Use a local `.env` entry for `ROUTERAI_API_KEY` and check current prices before opting in. The example below sets a 100 RUB budget for this cache, including interrupted requests. The builder reserves 2.50 RUB per million input tokens before each batch and checks the actual charge afterward. It stops on an unconfirmed charge or a rate above that estimate. The local limit cannot enforce a provider-side spending cap. Keep the existing cache and request ledger when resuming.

```bash
uv run --extra semantic python scripts/embed_pages.py --provider routerai --max-rub 100
```

Run the notebook again after the builds finish. `ranker-summary.csv` compares retrieval methods, `ranker-paired.csv` counts gains and losses against the automatic BM25 title rule, and `ranker-changes.csv` identifies the affected questions. `rankings.jsonl` contains the first twenty results with zero-based page indices. The chart is `ranker-comparison.png`. Search results measure annotated page coverage. They do not measure the correctness of a generated answer.
