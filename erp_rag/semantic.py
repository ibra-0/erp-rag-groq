"""Dense retrieval: E5 prefixes -> normalized embeddings -> cosine top-k.

Keep the TF-IDF baseline independent of optional neural dependencies.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .config import ROOT
from .retrieval import Chunk, Hit

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_CACHE = ROOT / ".cache" / "models"


class SemanticError(RuntimeError):
    pass


def load_encoder(*, local_only=False, revision=None, cache_folder=MODEL_CACHE):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise SemanticError("Установите зависимости: python -m pip install -r requirements-semantic.txt") from None
    try:
        return SentenceTransformer(
            MODEL_ID, device="cpu", cache_folder=str(cache_folder),
            local_files_only=local_only, trust_remote_code=False, revision=revision,
        )
    except Exception:
        raise SemanticError("Не удалось загрузить E5. Проверьте сеть или наличие модели в .cache/models.") from None


def encode_normalized(encoder, texts):
    matrix = np.asarray(encoder.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True,
        batch_size=16, show_progress_bar=False,
    ), dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise SemanticError("Модель вернула некорректные embeddings")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms == 0).any():
        raise SemanticError("Модель вернула нулевой embedding")
    return matrix / norms


def cosine_similarity(a, b) -> float:
    """Explicit formula for the lesson, independently checked against sklearn."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Ожидаются два конечных вектора одной размерности")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        raise ValueError("Cosine не определён для нулевого вектора")
    return float(np.clip(np.dot(a, b) / denominator, -1, 1))


class SemanticRetriever:
    def __init__(self, chunks: list[Chunk], *, encoder=None, local_only=False,
                 cache_folder: Path = MODEL_CACHE):
        if not chunks:
            raise ValueError("Нужен хотя бы один фрагмент")
        self.chunks = chunks
        if encoder is None:
            encoder = load_encoder(local_only=local_only, cache_folder=cache_folder)
        self.encoder = encoder
        # No TF-IDF stop-word removal: preserve sentences, conditions and negation.
        passages = ["passage: " + chunk.text for chunk in chunks]
        self.embeddings = self._encode(passages)
        if self.embeddings.shape[0] != len(chunks):
            raise SemanticError("Число embeddings не совпадает с числом фрагментов")

    def _encode(self, texts):
        return encode_normalized(self.encoder, texts)

    def search(self, question: str, top_k=3, min_score=-1.0) -> list[Hit]:
        if not 1 <= top_k <= 10 or not math.isfinite(min_score) or not -1 <= min_score <= 1:
            raise ValueError("Некорректные параметры semantic search")
        if not question.strip():
            return []
        query = self._encode(["query: " + question.strip()])[0]
        if query.shape[0] != self.embeddings.shape[1]:
            raise SemanticError("Размерности query и documents не совпадают")
        # Unit vectors: dot product equals cosine similarity.
        scores = np.clip(self.embeddings @ query, -1, 1)
        order = np.argsort(-scores, kind="stable")
        return [Hit(self.chunks[i], float(scores[i])) for i in order
                if scores[i] >= min_score][:top_k]
