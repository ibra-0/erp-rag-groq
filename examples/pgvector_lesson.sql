-- Lesson 6: artificial 3D vectors, not ERP embeddings from E5.
-- Run in the isolated erp_rag_lab database. No data is deleted.
\set ON_ERROR_STOP on

BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunking_vector_demo (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    content text NOT NULL,
    source text NOT NULL,
    embedding vector(3) NOT NULL
);

-- Re-running this lesson does not duplicate the three sample texts.
INSERT INTO chunking_vector_demo (content, source, embedding)
SELECT sample.content, sample.source, sample.embedding
FROM (
    VALUES
        ('Проведение инвентаризации склада', 'inventory.txt', '[1,0,0]'::vector),
        ('Оформление недостачи после инвентаризации', 'inventory.txt', '[0.9,0.1,0]'::vector),
        ('Согласование платежа поставщику', 'finance.txt', '[0,0,1]'::vector)
) AS sample(content, source, embedding)
WHERE NOT EXISTS (
    SELECT 1 FROM chunking_vector_demo existing
    WHERE existing.content = sample.content AND existing.source = sample.source
);

COMMIT;

SELECT
    id,
    content,
    source,
    round((1 - (embedding <=> '[1,0,0]'::vector))::numeric, 6) AS similarity
FROM chunking_vector_demo
ORDER BY embedding <=> '[1,0,0]'::vector, id
LIMIT 2;
