from unittest.mock import Mock

import pytest

from erp_rag.hybrid import HybridRetriever, reciprocal_rank_fusion
from erp_rag.retrieval import Chunk, Hit


def documents():
    return [Chunk("a.txt", i, i, str(i)) for i in range(1, 4)]


def test_rrf_consensus_over_single_engine_winner():
    a, b, c = documents()
    result = reciprocal_rank_fusion([
        [Hit(a, 10000), Hit(b, 0.01)], [Hit(c, 0.99), Hit(b, 0.98)]])
    assert result[0].chunk == b
    assert result[0].score == pytest.approx(2 / 62)
    assert result[0].ranks == (2, 2)


def test_rrf_ignores_scores_and_duplicate_votes():
    a, b, _ = documents()
    rankings = [[Hit(a, 0.01), Hit(a, 100), Hit(b, 999)], [Hit(b, -1)]]
    result = reciprocal_rank_fusion(rankings)
    assert len(result) == 2
    assert result[0].chunk == b
    assert next(r for r in result if r.chunk == a).score == pytest.approx(1 / 61)
    assert reciprocal_rank_fusion([[], []]) == []


def test_same_filename_does_not_merge_different_chunks_and_ties_are_stable():
    a, b, _ = documents()
    result = reciprocal_rank_fusion([[Hit(b, 1)], [Hit(a, 1)]])
    assert [r.chunk for r in result] == [a, b]


def test_hybrid_threshold_and_candidate_retrieval():
    a, b, c = documents()
    sparse, dense = Mock(), Mock()
    sparse.search.return_value = [Hit(a, 0.2), Hit(b, 0.1)]
    dense.search.return_value = [Hit(c, 0.9), Hit(b, 0.8)]
    retriever = HybridRetriever(sparse, dense)
    assert retriever.search("вопрос", top_k=1)[0].chunk == b
    sparse.search.assert_called_with("вопрос", top_k=10, min_score=0.0)
    dense.search.assert_called_with("вопрос", top_k=10, min_score=-1.0)
    assert retriever.search("вопрос", min_score=0.18) == []
    assert retriever.search(" ") == []
