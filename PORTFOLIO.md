# Проект в портфолио и на собеседовании

ERP RAG Assistant — учебное приложение для русскоязычных ERP-регламентов.
Python, TF-IDF, multilingual E5, PostgreSQL/pgvector, RRF, Groq,
FastAPI и Docker Compose. Данные синтетические; production-пользователей нет.

## Формулировка для резюме

**ERP RAG Assistant — учебный AI Engineering проект**

- Разработал RAG-прототип с TF-IDF, Sentence Transformers E5, pgvector и Hybrid RRF;
  добавил источники и обработку отказов/ошибок Groq API.
- Сравнил retrieval на 10 размеченных вопросах: TF-IDF Recall@3 0.857 и MRR@3 0.786
  на 7 вопросах с ответами; оставил baseline по результатам измерений.
- Добавил FastAPI, браузерный чат, versioned ingestion без дубликатов и Docker Compose
  с постоянной БД; проверил 90 тестами без API и отдельной реальной интеграцией.

English:

**ERP RAG Assistant — AI Engineering learning project**

- Built a Python RAG prototype with TF-IDF, multilingual E5, pgvector and RRF hybrid
  retrieval, source citations, and Groq API error handling.
- Compared retrieval on a 10-query diagnostic set; retained TF-IDF after measuring
  Recall@3 of 0.857 and MRR@3 of 0.786 on seven answerable queries.
- Implemented FastAPI, a browser UI, versioned idempotent ingestion and persistent
  Docker Compose services; validated behavior with 90 offline tests and integration checks.

Используйте формулировки после самостоятельного разбора реализованных частей.
Проект создавался с помощью ИИ-наставника: объясните, какие решения разбирали
и какие части умеете воспроизвести. Не называйте метрику «accuracy 85.7%»,
проект production-системой или коммерческим опытом. GitHub Actions workflow
подготовлен; успешный CI можно указывать после фактического запуска на GitHub.

## Демонстрация на 5 минут

1. Показать схему documents → chunks → retrieval → контекст → Groq → проверка ссылок.
2. Спросить о времени бэкапа в режиме поиска и раскрыть `training.txt`.
3. Переключить retriever и объяснить различие шкал TF-IDF, cosine E5 и RRF.
4. Показать ответ Groq с `[S1]`; объяснить границу между ссылкой и истинностью.
5. Разобрать таблицу эксперимента и провал с «бэкапами» или неизвестным регионом.
6. Показать тесты и объяснить, зачем кроме моков проверяли реальные БД/модель.

## Что нужно уметь объяснить

- Почему после L2 normalization cosine считается через dot product?
- Зачем E5 нужны префиксы query и passage?
- Почему нельзя складывать raw TF-IDF и E5 score, как это решает RRF?
- Чем Recall@3 отличается от Hit@3 и MRR@3?
- Почему retrieval может найти похожий текст без ответа на вопрос?
- Как fingerprint делает ingestion повторяемым и что происходит при ошибке?
- Почему pgvector не означает наличие ANN-индекса?
- Что потребуется перед подключением настоящих ERP-данных и пользователей?

## Что показал reranking

MiniLM повысил MRR@3 TF-IDF с 0,786 до 0,929 на семи вопросах с ответами.
Медиана запроса выросла с 0,86 до 62,73 мс на CPU Mac.
На собеседовании можно разобрать, как один и тот же набор кандидатов позволяет
измерить эффект перестановки и почему для решения по умолчанию нужна независимая
выборка. [Результаты и воспроизведение](PRACTICE_RERANK.md).
