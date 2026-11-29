import json
from unittest.mock import Mock

import pytest

from erp_rag.config import Settings
from erp_rag.pipeline import ask, validate_answer
from erp_rag.retrieval import Retriever, load_chunks


def test_refusal_before_api(kb):
    generate = Mock(side_effect=AssertionError("Must not call API"))
    result = ask("Космические единороги", Retriever(load_chunks(kb)), Settings(), generate)
    assert result.refused and not result.sources
    assert result.reason == "no_context"
    generate.assert_not_called()


def test_distinguish_model_refusal_from_invalid_output(kb):
    hits = Retriever(load_chunks(kb)).search("Инвентаризация склада")
    refused = validate_answer('{"insufficient_context":true,"answer":"","sources":[]}', hits)
    malformed = validate_answer('not JSON', hits)
    assert refused.reason == "model_refusal"
    assert malformed.reason == "invalid_output"
    assert "JSON" in malformed.answer


def test_answer_citations_are_resolved_to_retrieved_chunks(kb):
    generate = Mock(return_value=json.dumps({
        "answer": "Пересчитайте фактические остатки склада. [S1]",
        "sources": ["S1"], "insufficient_context": False,
    }))
    result = ask("Инвентаризация склада", Retriever(load_chunks(kb)), Settings(), generate)
    assert not result.refused
    sid, hit = result.sources[0]
    assert sid == "S1" and hit.chunk.source == "inventory.txt"
    generate.assert_called_once()


@pytest.mark.parametrize("raw", [
    "not JSON", "null", "[]",
    '{"answer":"Да [S999]","sources":["S999"],"insufficient_context":false}',
    '{"answer":"Да [S1] [invented.txt]","sources":["S1"],"insufficient_context":false}',
    '{"answer":"Да [S1]","sources":[],"insufficient_context":false}',
    '{"answer":"Да [S1]","sources":[1],"insufficient_context":false}',
    '{"answer":"Да [S1]","sources":["S1"],"insufficient_context":"false"}',
    '{"answer":"","sources":[],"insufficient_context":true}',
])
def test_fail_closed_output_validation(kb, raw):
    hits = Retriever(load_chunks(kb)).search("Инвентаризация склада")
    result = validate_answer(raw, hits)
    assert result.refused and not result.sources


def test_valid_structured_sources_render_missing_inline_references(kb):
    hits = Retriever(load_chunks(kb)).search("Инвентаризация склада")
    raw = json.dumps({"answer": "Пересчитайте фактические остатки склада.",
                      "sources": ["S1"], "insufficient_context": False})
    result = validate_answer(raw, hits)
    assert not result.refused
    assert result.answer.endswith("[S1]")
    assert result.sources[0][1] == hits[0]


@pytest.mark.parametrize("question", ["", "   ", "а" * 2001])
def test_invalid_question(kb, question):
    generate = Mock()
    with pytest.raises(ValueError):
        ask(question, Retriever(load_chunks(kb)), Settings(), generate)
    generate.assert_not_called()
