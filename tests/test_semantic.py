import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

from erp_rag.compare import ranking_metrics
from erp_rag.retrieval import Chunk, Hit
from erp_rag.semantic import SemanticRetriever, cosine_similarity


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(texts)
        if texts[0].startswith("passage: "):
            return np.array([[3, 0], [0, 4], [-2, 0]])
        return np.array([[2, 0]])


def test_cosine_matches_independent_library():
    a, b = [1, 2, 3], [4, 1, -2]
    assert cosine_similarity(a, b) == pytest.approx(sklearn_cosine([a], [b])[0, 0])
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 0])


def test_rank_threshold_prefixes_and_no_document_reencoding():
    chunks = [Chunk("a.txt", i + 1, i + 1, str(i)) for i in range(3)]
    encoder = FakeEncoder()
    retriever = SemanticRetriever(chunks, encoder=encoder)
    assert np.allclose(np.linalg.norm(retriever.embeddings, axis=1), 1)
    hits = retriever.search("вопрос", top_k=3)
    assert [h.chunk for h in hits] == chunks
    assert [h.score for h in hits] == pytest.approx([1, 0, -1])
    assert retriever.search("вопрос", top_k=1)[0].chunk == chunks[0]
    assert len(retriever.search("вопрос", min_score=0.5)) == 1
    assert len(encoder.calls[0]) == 3
    assert encoder.calls[0][0] == "passage: 0"
    assert all(call == ["query: вопрос"] for call in encoder.calls[1:])


def test_metrics_multi_chunk_and_no_answer():
    a, b, c = [Chunk("a.txt", i, i, str(i)) for i in range(3)]
    hits = [Hit(c, 0.9), Hit(a, 0.8)]
    metrics = ranking_metrics(hits, {a, b})
    assert metrics["recall_at_1"] == 0
    assert metrics["recall_at_3"] == 0.5
    assert metrics["reciprocal_rank_at_3"] == 0.5
    assert ranking_metrics(hits, set()) is None
