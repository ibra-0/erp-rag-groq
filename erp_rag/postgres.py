"""Versioned corpus ingestion and exact pgvector retrieval (no ANN index)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from contextlib import contextmanager
from dataclasses import asdict

from dotenv import load_dotenv

from .config import ROOT
from .retrieval import Chunk, Hit
from .semantic import MODEL_ID, encode_normalized, load_encoder

LOCAL_DSN = "postgresql://rag:rag_local_demo@127.0.0.1:5433/erp_rag_lab"
DIMENSIONS = 384
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS erp_rag_snapshots (
    snapshot_id text PRIMARY KEY,
    collection text NOT NULL,
    profile jsonb NOT NULL,
    active boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS erp_rag_one_active_snapshot
ON erp_rag_snapshots (collection) WHERE active;
CREATE TABLE IF NOT EXISTS erp_rag_chunks (
    snapshot_id text NOT NULL REFERENCES erp_rag_snapshots(snapshot_id),
    ordinal integer NOT NULL CHECK (ordinal >= 0),
    source text NOT NULL,
    start_line integer NOT NULL CHECK (start_line > 0),
    end_line integer NOT NULL CHECK (end_line >= start_line),
    content text NOT NULL,
    content_hash text NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (snapshot_id, ordinal)
);
"""


class DatabaseError(RuntimeError):
    """Safe message: do not echo DSN, password, or raw database errors."""


@contextmanager
def connection(*, prepare=False):
    try:
        import psycopg
        from pgvector.psycopg import register_vector
    except ImportError:
        raise DatabaseError("Установите зависимости: python -m pip install -r requirements-postgres.txt") from None
    load_dotenv(ROOT / ".env", override=False)
    dsn = os.getenv("DATABASE_URL", "").strip() or LOCAL_DSN
    try:
        with psycopg.connect(dsn, connect_timeout=5) as conn:
            conn.execute("SET LOCAL statement_timeout = '30s'")
            if prepare:
                conn.execute(SCHEMA)
            register_vector(conn)
            yield conn
    except psycopg.Error:
        raise DatabaseError("Ошибка PostgreSQL. Проверьте DATABASE_URL, контейнер и запуск erp_rag.ingest.") from None


def check_collection(collection):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", collection):
        raise ValueError("collection: используйте 1–64 буквы, цифры, _ или -")


def embedding_profile(encoder):
    revision = getattr(encoder[0].auto_model.config, "_commit_hash", None)
    if not revision:
        raise DatabaseError("Не удалось определить revision embedding-модели")
    return {"model": MODEL_ID, "revision": revision, "dimensions": DIMENSIONS,
            "encoding": "e5-v1:mean-pooling:l2:float32",
            "query_prefix": "query: ", "document_prefix": "passage: ",
            "chunker": "paragraph-max900-v1"}


def snapshot_fingerprint(chunks, profile, collection):
    payload = {"collection": collection, "profile": profile,
               "chunks": [asdict(c) for c in chunks]}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def activate(conn, collection, snapshot_id):
    # Both changes commit together: readers see either the old or new snapshot.
    conn.execute("UPDATE erp_rag_snapshots SET active=false WHERE collection=%s AND active", (collection,))
    conn.execute("UPDATE erp_rag_snapshots SET active=true WHERE snapshot_id=%s", (snapshot_id,))


def ingest_chunks(chunks, encoder, *, collection="erp"):
    check_collection(collection)
    if not chunks:
        raise ValueError("Нельзя активировать пустую базу")
    profile = embedding_profile(encoder)
    snapshot_id = snapshot_fingerprint(chunks, profile, collection)
    with connection(prepare=True) as conn:
        # Serialize writers for this corpus, including simultaneous re-ingestion.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s)::bigint)", (collection,))
        existing = conn.execute("SELECT count(*) FROM erp_rag_chunks WHERE snapshot_id=%s", (snapshot_id,)).fetchone()[0]
        if existing:
            if existing != len(chunks):
                raise DatabaseError("Снимок повреждён: число фрагментов не совпадает")
            activate(conn, collection, snapshot_id)
            return {"snapshot_id": snapshot_id, "chunks": existing, "inserted": 0, "reused": True}
        matrix = encode_normalized(encoder, ["passage: " + c.text for c in chunks])
        if matrix.shape != (len(chunks), DIMENSIONS):
            raise DatabaseError("Ожидаются embeddings формы (число фрагментов, 384)")
        conn.execute("INSERT INTO erp_rag_snapshots (snapshot_id, collection, profile) VALUES (%s,%s,%s::jsonb)",
                     (snapshot_id, collection, json.dumps(profile)))
        with conn.cursor() as cursor:
            cursor.executemany("""
                INSERT INTO erp_rag_chunks
                (snapshot_id, ordinal, source, start_line, end_line, content, content_hash, embedding)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
            """, [(snapshot_id, i, c.source, c.start_line, c.end_line, c.text,
                    hashlib.sha256(c.text.encode()).hexdigest(), matrix[i]) for i, c in enumerate(chunks)])
        activate(conn, collection, snapshot_id)
    return {"snapshot_id": snapshot_id, "chunks": len(chunks), "inserted": len(chunks), "reused": False}


class PgVectorRetriever:
    def __init__(self, *, collection="erp", local_only=False):
        check_collection(collection)
        with connection() as conn:
            row = conn.execute("SELECT snapshot_id, profile FROM erp_rag_snapshots WHERE collection=%s AND active", (collection,)).fetchone()
        if row is None:
            raise DatabaseError("Нет активного снимка. Выполните python -m erp_rag.ingest --local-model")
        self.snapshot_id, self.profile = row
        if self.profile.get("model") != MODEL_ID or self.profile.get("dimensions") != DIMENSIONS:
            raise DatabaseError("Несовместимый профиль embeddings")
        self.encoder = load_encoder(local_only=local_only, revision=self.profile["revision"])

    def load_chunks(self):
        """Sparse and dense retrieval must use the same immutable corpus."""
        with connection() as conn:
            rows = conn.execute("""
                SELECT source, start_line, end_line, content FROM erp_rag_chunks
                WHERE snapshot_id=%s ORDER BY ordinal
            """, (self.snapshot_id,)).fetchall()
        return [Chunk(*row) for row in rows]

    def search(self, question, top_k=3, min_score=-1.0):
        if not 1 <= top_k <= 10 or not math.isfinite(min_score) or not -1 <= min_score <= 1:
            raise ValueError("Некорректные параметры поиска")
        if not question.strip():
            return []
        query = encode_normalized(self.encoder, ["query: " + question.strip()])[0]
        if query.shape != (DIMENSIONS,):
            raise DatabaseError("Размерность query embedding должна быть 384")
        with connection() as conn:
            rows = conn.execute("""
                SELECT source, start_line, end_line, content,
                       greatest(-1.0, least(1.0, 1 - (embedding <=> %s))) AS score
                FROM erp_rag_chunks
                WHERE snapshot_id=%s AND 1 - (embedding <=> %s) >= %s
                ORDER BY embedding <=> %s, ordinal LIMIT %s
            """, (query, self.snapshot_id, query, min_score, query, top_k)).fetchall()
        return [Hit(Chunk(source, first, last, content), float(score))
                for source, first, last, content, score in rows]
