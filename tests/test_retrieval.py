from pathlib import Path

import pytest

from erp_rag.config import ROOT
from erp_rag.retrieval import Retriever, load_chunks


def test_chunks_preserve_provenance(kb):
    chunks = load_chunks(kb)
    assert len(chunks) == 3
    assert (chunks[0].source, chunks[0].start_line, chunks[0].end_line) == ("inventory.txt", 1, 2)
    assert chunks[1].start_line == 4


def test_chunk_bound_and_empty_files(tmp_path):
    (tmp_path / "long.txt").write_text("а" * 2001, encoding="utf-8")
    (tmp_path / "empty.txt").write_text("\n\n", encoding="utf-8")
    chunks = load_chunks(tmp_path)
    assert len(chunks) == 3
    assert all(len(c.text) <= 900 for c in chunks)
    assert "".join(c.text for c in chunks) == "а" * 2001


def test_rank_top_k_and_threshold(kb):
    retriever = Retriever(load_chunks(kb))
    hits = retriever.search("инвентаризация склада", top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.source == "inventory.txt"
    assert hits[0].score >= 0.18
    assert not retriever.search("инвентаризация", min_score=1)
    assert not retriever.search("космические единороги")
    assert not retriever.search("zzzzzz qqqqqq", min_score=0)
    assert not retriever.search("как и что в")


def test_russian_word_endings(kb):
    hits = Retriever(load_chunks(kb)).search("Кто согласует скидку покупателю?")
    assert hits and hits[0].chunk.source == "sales.txt"


@pytest.mark.parametrize("question,source", [
    ("Как провести инвентаризацию склада?", "inventory.txt"),
    ("Как оформить закупку?", "purchasing.txt"),
    ("Кто согласовывает скидку покупателю?", "sales.txt"),
    ("Как закрыть месяц?", "finance.txt"),
    ("Как выдать доступ сотруднику?", "access.txt"),
])
def test_real_erp_questions(question, source):
    hits = Retriever(load_chunks(ROOT / "knowledge_base")).search(question)
    assert hits and hits[0].chunk.source == source


@pytest.mark.parametrize("missing", [False, True])
def test_empty_or_missing_knowledge_base(tmp_path, missing):
    with pytest.raises(ValueError):
        load_chunks(tmp_path / "missing" if missing else tmp_path)


def test_empty_vocabulary(tmp_path):
    (tmp_path / "bad.txt").write_text("!!!  .", encoding="utf-8")
    with pytest.raises(ValueError, match="индексируемых"):
        Retriever(load_chunks(tmp_path))
