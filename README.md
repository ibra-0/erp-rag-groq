# ERP RAG Assistant

Учебный помощник по русскоязычным ERP-регламентам: ищет контекст, отвечает через
Groq и показывает источники. Четыре способа retrieval, их сравнение на размеченных
вопросах, HTTP API и браузерный интерфейс.

**Python · FastAPI · scikit-learn · Sentence Transformers · PostgreSQL/pgvector · Groq · Docker Compose**

![Интерфейс ERP RAG Assistant](docs/images/erp-chat-desktop.jpg)

## Возможности

- TF-IDF по словам и символьным n-граммам, E5 semantic search в памяти и PostgreSQL,
  Hybrid Search через Reciprocal Rank Fusion (RRF).
- Top-k, порог поиска и отказ до LLM, когда нет прошедших порог фрагментов.
- JSON-ответ модели, проверка ID источников и ссылки на файлы/строки.
- Версионирование корпуса: атомарные снимки, повторная загрузка без дубликатов.
- CLI, FastAPI `/ask`, Swagger `/docs`, чат с раскрытием исходного контекста.
- Docker Compose с постоянными volumes; 90 тестов без реального API.

База: **6 вымышленных ERP-документов, 22 фрагмента**, без клиентских данных.
По умолчанию используется TF-IDF: на текущем наборе он показал лучший MRR.

## Быстрый запуск: Docker

Нужен работающий Docker Desktop с Compose. Перейдите в папку проекта.
Для новой установки создайте `.env`:

```bash
cp .env.example .env
```

Если `.env` уже существует, сохраните его. Добавьте собственный `GROQ_API_KEY`
для генерации. Без ключа работает режим **«Только поиск»** с TF-IDF.

```bash
docker compose up -d --build --wait
```

Откройте [чат](http://127.0.0.1:8001/) или [Swagger](http://127.0.0.1:8001/docs).
Спросите: «Когда создаётся резервная копия?» — источник содержит «ежедневно в 23:00».
Порт задаётся через `APP_PORT`, по умолчанию 8001. Первая сборка скачивает
зависимости и может занять значительное время.

Для E5, pgvector и Hybrid выполните ingestion:

```bash
docker compose run --rm ingest
docker compose restart app
```

Скачается `intfloat/multilingual-e5-small`; embeddings размерности 384 загрузятся
в PostgreSQL. Затем выберите retriever в UI. Начните с «Только поиск»:
для генерации с E5/pgvector/Hybrid требуется явный порог, он ещё не откалиброван.
Порог TF-IDF нельзя переносить на cosine E5 или RRF.

Модель хранится в volume `models`, база — в `postgres_data`.
Обычный `docker compose down` сохраняет их; `down -v` удаляет volumes.
Подробности, перенос скачанного кеша и диагностика — [PRACTICE_DOCKER.md](PRACTICE_DOCKER.md).

## Запуск без Docker

Для базового CLI достаточно Python и TF-IDF; PostgreSQL и E5 не обязательны.
Проверены macOS arm64 / Python 3.9.6 и Docker Linux arm64 / Python 3.11.18.
Для новой установки рекомендуется Python 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m erp_rag "Как провести инвентаризацию склада?" --offline
```

Для генерации добавьте ключ в локальный `.env` и уберите `--offline`.
Для API и интерфейса:

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn erp_rag.api:app --host 127.0.0.1 --port 8000
```

Полные команды, Windows, параметры `.env` и ошибки — [CLI_GUIDE.md](CLI_GUIDE.md).
Опциональные зависимости: `requirements-semantic.txt`, `requirements-postgres.txt`.

## Архитектура

```mermaid
flowchart TD
    KB["UTF-8 ERP-документы"] --> C["Абзацы до 900 символов + строки источника"]
    C --> T["TF-IDF: слова + char n-grams"]
    C --> E["E5: passage prefix + L2 normalization"]
    E --> M["Векторы в памяти"]
    E --> P["Снимки PostgreSQL · pgvector"]
    T --> H["Hybrid · RRF"]
    P --> H
    Q["Вопрос из UI / API / CLI"] --> R["Выбранный retriever"]
    T --> R
    M --> R
    P --> R
    H --> R
    R --> K["Top-k + порог"]
    K --> O["Только поиск: фрагменты"]
    K --> G["Groq Chat Completions"]
    K --> N["Нет контекста: отказ до LLM"]
    G --> V["Проверка JSON и ID источников"]
    V --> A["Ответ со ссылками / отказ / ошибка"]
```

PostgreSQL использует точный cosine search, ANN-индекса нет. В Compose БД доступна
приложению по `db:5432`, её порт на хост не опубликован. Вопросы независимы:
история отображается в браузере, но не передаётся в LLM.

## Результаты эксперимента

10 диагностических вопросов: 7 с ответами, 3 без ответа. Один снимок корпуса,
общая разметка, top-k=3; RRF k=60, до 10 кандидатов от каждого движка.
Ranking-метрики усреднены по 7 вопросам с ответами, пороги отключены.

| Метод | Recall@3 | MRR@3 |
|---|---:|---:|
| TF-IDF | 0.857 | **0.786** |
| E5 / pgvector | 0.714 | 0.714 |
| Hybrid / RRF | 0.857 | 0.762 |

Hybrid сравнялся с TF-IDF по Recall@3, но уступил по MRR, поэтому остаётся
экспериментальным режимом. Это малая выборка, использованная при разработке,
**не независимый benchmark и не оценка точности ответов LLM**.
На вопросах о неизвестных регионе и шифровании бэкапов похожий текст находится,
хотя ответа в нём нет: высокий score не доказывает достаточность контекста.

[Протокол, метрики и неудачные случаи](docs/EVALUATION.md) ·
[Отчёт по каждому вопросу](docs/results/hybrid-comparison.json).

В отдельном эксперименте MiniLM переставил те же 10 кандидатов. С ним TF-IDF и
E5 в памяти получили Recall@3 1,000 и MRR@3 0,929 на семи вопросах с ответами.
Медиана выросла примерно до 63–66 мс на CPU. Все три вопроса без ответа
по-прежнему получали кандидатов. [Протокол и результаты reranking](PRACTICE_RERANK.md).

## Проверки и CI

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest
```

Или в Docker:

```bash
docker compose build tests
docker compose run --rm tests
```

90 тестов прошли на Mac и в Linux arm64-контейнере 27.11.2026.
Моки проверяют retrieval, RRF, provenance, API/CLI, JSON, ссылки и ошибки провайдера.
Тесты блокируют реальную сеть; Docker-тесты дополнительно запускаются без сети.
Отдельно проверены настоящие E5/PostgreSQL: 22 × 384, ingestion без дубликатов,
совпадение top-3 с поиском в памяти на 8 вопросах и rollback снимка.
База и модель сохранились после пересоздания контейнеров.

[Workflow CI](.github/workflows/tests.yml) запускает тесты на push/pull request
с Python 3.11 без API-ключей. Первый запуск на GitHub будет после публикации;
Docker, скачивание E5 и реальные API не входят в этот job.
История локальных проверок — [VERIFICATION.txt](VERIFICATION.txt).

## Ограничения и стоимость

- При генерации вопрос и контекст отправляются Groq. «Только поиск» не вызывает Groq;
  установке зависимостей и первой загрузке E5 нужен интернет.
- Используется OpenAI-compatible Groq API с `openai/gpt-oss-20b`. SDK `openai`
  не означает оплату OpenAI. Free Plan ограничен квотами; доступность зависит
  от аккаунта. Проверяйте [модели](https://console.groq.com/docs/models) и
  [лимиты Groq](https://console.groq.com/docs/rate-limits).
- Проверка ID ссылок не доказывает истинность утверждений. Порог сходства
  не проверяет наличие ответа. Отказы требуют отдельной калибровки и оценки.
- Нет пользовательской авторизации, ERP ACL, TLS, нагрузочных измерений и мониторинга.
  Это локальный учебный прототип.
- Прямые версии зависимостей закреплены; полного транзитивного lock-файла нет.
  Docker amd64 отдельно не проверялся; E5 в Docker проверяли с переносом кеша.

`.env`, окружения Python и кеш модели исключены из Git и Docker build context.
Пароль БД в Compose — публичное учебное значение для изолированной локальной базы.

## Код и учебные материалы

| Модуль | Назначение |
|---|---|
| `retrieval.py` | Chunking, provenance, TF-IDF |
| `semantic.py` | E5, префиксы, нормализация, cosine |
| `postgres.py` | Идемпотентный ingestion, снимки, pgvector |
| `hybrid.py` | RRF слияние рангов |
| `pipeline.py`, `llm.py` | Retrieval → Groq → проверка ответа |
| `api.py`, `web/` | API и интерфейс |
| `compare_hybrid.py` | Сравнение поиска по общей разметке |

Модули находятся в `erp_rag/`.
Уроки: [embeddings](PRACTICE_EMBEDDINGS.md), [PostgreSQL](PRACTICE_POSTGRES.md),
[Hybrid](PRACTICE_HYBRID.md), [API](PRACTICE_API.md), [UI](PRACTICE_UI.md),
[Docker](PRACTICE_DOCKER.md), [reranking](PRACTICE_RERANK.md).
Описание для резюме и план демонстрации — [PORTFOLIO.md](PORTFOLIO.md).
