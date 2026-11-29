"""Equal-weight reciprocal rank fusion of TF-IDF and pgvector rankings."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .retrieval import Chunk, Hit, Retriever


@dataclass(frozen=True)
class FusionResult:
    chunk: Chunk
    score: float
    ranks: tuple  # One-based rank in each engine, or None when absent.


def reciprocal_rank_fusion(rankings, rank_constant=60):
    if not isinstance(rank_constant, int) or rank_constant < 1:
        raise ValueError("rank_constant должен быть положительным целым")
    ranks = {}
    for engine, hits in enumerate(rankings):
        for position, hit in enumerate(hits, 1):
            entry = ranks.setdefault(hit.chunk, [None] * len(rankings))
            # A repeated chunk in one engine must not get extra votes.
            if entry[engine] is None:
                entry[engine] = position
    fused = [FusionResult(chunk, sum(1 / (rank_constant + p) for p in positions if p is not None),
                          tuple(positions)) for chunk, positions in ranks.items()]
    return sorted(fused, key=lambda r: (-r.score, r.chunk.source, r.chunk.start_line,
                                      r.chunk.end_line, r.chunk.text))


class HybridRetriever:
    def __init__(self, sparse, dense, *, candidate_k=10, rank_constant=60):
        if not 1 <= candidate_k <= 10 or not isinstance(rank_constant, int) or rank_constant < 1:
            raise ValueError("Некорректные параметры RRF")
        self.sparse, self.dense = sparse, dense
        self.candidate_k, self.rank_constant = candidate_k, rank_constant

    @classmethod
    def from_postgres(cls, *, collection="erp", local_only=False):
        from .postgres import PgVectorRetriever
        dense = PgVectorRetriever(collection=collection, local_only=local_only)
        # Build TF-IDF from DB texts rather than possibly edited local files.
        # This also preserves doc identity when combining the two rankings.
        return cls(Retriever(dense.load_chunks()), dense)

    def explain(self, question, top_k=3, min_score=0.0):
        if not 1 <= top_k <= self.candidate_k or not math.isfinite(min_score) or not 0 <= min_score <= 1:
            raise ValueError("Некорректные параметры hybrid search")
        if not question.strip():
            return []
        sparse = self.sparse.search(question, top_k=self.candidate_k, min_score=0.0)
        dense = self.dense.search(question, top_k=self.candidate_k, min_score=-1.0)
        fused = reciprocal_rank_fusion([sparse, dense], self.rank_constant)
        return [r for r in fused if r.score >= min_score][:top_k]

    def search(self, question, top_k=3, min_score=0.0):
        return [Hit(r.chunk, r.score) for r in self.explain(question, top_k, min_score)]
