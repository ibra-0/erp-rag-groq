# Урок 8: локальный HTTP API

## Идея

FastAPI — слой HTTP над существующим pipeline. Он принимает JSON, проверяет
вопрос и параметры, вызывает retrieval/generation и сериализует ответ.
Uvicorn — ASGI-сервер, который принимает HTTP-соединения и запускает FastAPI.
Готовый endpoint: метод HTTP + путь; здесь GET /health и POST /ask.

API слушает только 127.0.0.1:8000. Это локальный учебный сервис без авторизации.
Он не настроен для публичной публикации. Groq остаётся внешним облачным сервисом:
в режиме generation ему отправляются вопрос и найденный текст, как и в CLI.

## Установка и запуск

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn erp_rag.api:app --host 127.0.0.1 --port 8000
```

Если запускаете сервер самостоятельно, терминал занят до Ctrl+C.
Второй экземпляр на том же порту запускать не нужно.
Проверка API: http://127.0.0.1:8000/docs
Проверка процесса: http://127.0.0.1:8000/health
Машиночитаемая схема: http://127.0.0.1:8000/openapi.json
На корневом пути / теперь находится интерфейс чата из урока 9. Для проверки API открывайте /docs.

В /docs раскройте POST /ask, нажмите Try it out, вставьте JSON и Execute:

```json
{
  "question": "Когда создаётся резервная копия?",
  "retriever": "tfidf",
  "top_k": 1,
  "offline": true
}
```

`offline: true` возвращает найденный текст и metadata без вызова Groq. Поле
answer при этом null, а mode = retrieval. Для генерации установите offline=false.
В этом случае используется GROQ_API_KEY сервера из локального .env; ключ нельзя
передавать в теле запроса. Неизвестные поля отклоняются.

Пример запроса из второго терминала:

```bash
curl http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Когда создаётся резервная копия?","retriever":"tfidf","top_k":1,"offline":true}'
```

## Контракт /ask

question: непустая строка после удаления пробелов по краям, до 2000 символов.
retriever: tfidf (default), semantic, pgvector или hybrid.
top_k: целое 1..10; если не передано, используется настройка сервера.
min_score: конечное число 0..1. Для TF-IDF default берётся из .env.
offline: строгий bool; default false означает генерацию через Groq.

Для dense/hybrid в generation-режиме min_score обязателен: чужой порог TF-IDF
не применяется. В исследовательском offline-режиме он равен 0 при отсутствии поля.
Для hybrid максимум текущей формулы RRF = 2/61; большее значение получает 422.
Ни один из этих исследовательских defaults не считается калибровкой отказов.

Ответ содержит mode, retriever, score_type, min_score, answer, refused, reason,
sources, elapsed_ms и snapshot_id. Каждый source содержит id (S1...), имя файла,
начальную/конечную строку, score и исходный текст. Абсолютные серверные пути не
возвращаются. В generation sources привязаны к ссылкам [S1] в ответе.
score_type явно различает tfidf_blended_cosine, cosine и rrf.

## HTTP-статусы

| Код | Смысл |
|---|---|
| 200 | Успешный ответ, retrieval или нормальный отказ no_context/model_refusal |
| 422 | Некорректный JSON, вопрос или параметры |
| 429 | Groq ограничил частоту; числовой Retry-After передаётся, если есть |
| 502 | Ошибка Groq или невалидный JSON/источники в его ответе |
| 503 | Нет ключа/доступа к модели, соединения или нужного retriever |
| 504 | Тайм-аут Groq |
| 500 | Непредвиденная внутренняя ошибка без её деталей в ответе |

Ошибки валидации не отражают присланные input-значения. DSN, ключи, сырые ошибки
БД/провайдера и исключения не возвращаются. Причины ожидаемых ошибок имеют code/message.
Без контекста pipeline не вызывает LLM. Успешный HTTP-ответ с refused=true —
обработанный запрос, а не поломка сервера.

## Жизненный цикл

Настройки и TF-IDF загружаются один раз при старте (lifespan). Другие retrievers
создаются лениво, по одному экземпляру на backend; инициализация защищена lock.
Модели загружаются только из локального кэша. Для опциональных backend нужны
соответствующие requirements-semantic.txt / requirements-postgres.txt и БД.
Их недоступность не мешает запуску API с TF-IDF.

GET /health — liveness, а не проверка ключа Groq, свободной квоты или готовности
всех optional backend. loaded_retrievers показывает только уже созданные экземпляры.
После изменения .env/файлов или нового снимка PostgreSQL перезапустите API, чтобы
его кэш начал использовать новую версию. Коллекция PostgreSQL в этом API — erp.
HTTP-клиент не может выбирать произвольный каталог базы или изменять её через API.

Обработчик POST объявлен обычным def. FastAPI запускает его в thread pool:
синхронные HTTP/SQL вызовы не блокируют основной event loop. Масштабирование,
ограничения параллелизма и production-деплой — отдельная следующая работа.

## Проверка

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
python examples/check_api.py --output api-check.json
```

Последняя команда проверяет работающий сервер, включая локальный PostgreSQL;
это явная integration-проверка, не часть обычного pytest. Для одного реального
запроса Groq используйте `python examples/check_api.py --live`.

Проверено 27.11.2026: 89 тестов без сети прошли, pip check прошёл. Настоящие HTTP
запросы проверили /health, /docs, /openapi.json, TF-IDF, pgvector, 422 и отказ без
контекста. Живой /ask через Groq ответил про 23:00 со ссылкой на training.txt.
Тайм-ауты и ошибки Groq проверяются в тестах подменой зависимости, не искусственным
расходованием API-квоты. Запуск тестов не требует реального ключа.

Основной код: erp_rag/api.py. Общий RAG pipeline не дублируется.

Источники:
- https://fastapi.tiangolo.com/tutorial/body/
- https://fastapi.tiangolo.com/advanced/events/
- https://fastapi.tiangolo.com/async/
