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
