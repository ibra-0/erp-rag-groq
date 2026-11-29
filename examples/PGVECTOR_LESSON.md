# Урок 6: SQL-поиск по векторам

Учебный контейнер: `erp-rag-pgvector`, база: `erp_rag_lab`, роль: `rag`.
Образ: `pgvector/pgvector:pg16`. Данные хранятся в volume `erp_rag_pgdata`.
Порт компьютера `127.0.0.1:5433` направлен на PostgreSQL контейнера `5432`.
Демонстрационный локальный пароль: `rag_local_demo`.

Из корня проекта повторить SQL-занятие:

```bash
docker exec -i erp-rag-pgvector psql -X -U rag -d erp_rag_lab < examples/pgvector_lesson.sql
```

Войти в psql для самостоятельных запросов:

```bash
docker exec -it erp-rag-pgvector psql -X -U rag -d erp_rag_lab
```

Затем внутри psql:

```sql
SELECT content, source, embedding FROM chunking_vector_demo;

SELECT content, 1 - (embedding <=> '[1,0,0]'::vector) AS similarity
FROM chunking_vector_demo
ORDER BY embedding <=> '[1,0,0]'::vector, id
LIMIT 2;
```

`<=>` вычисляет cosine distance, а `1 - distance` — cosine similarity.
Сортировка расстояний ASC и LIMIT 2 соответствует поиску top-2.
Здесь точный перебор строк; ANN-индекс не создавался.

В таблице три искусственных 3-мерных вектора. Координаты назначены вручную,
нейросетевая модель их не вычисляла. Для `[1,0,0]` similarity равна 1,
для `[0.9,0.1,0]` — приблизительно 0.993884, для `[0,0,1]` — 0.
Наш encoder E5 возвращает 384 координаты; перенос настоящей ERP-базы —
следующее отдельное упражнение. Рабочий RAG пока использует прежние retrievers.

SQL-скрипт запускается в транзакции, не удаляет данные и не добавляет повторно
те же три текста при последовательных запусках. `CREATE EXTENSION vector`
включает уже установленное расширение именно в выбранной базе.

Для выхода из psql: `\q`. Для остановки контейнера: `docker stop erp-rag-pgvector`.
Для последующего запуска: `docker start erp-rag-pgvector` (при работающем Docker Desktop).
Повторять `docker run` для существующего контейнера не требуется.

Первоисточник: https://github.com/pgvector/pgvector#querying
