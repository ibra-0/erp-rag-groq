import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from erp_rag.api import create_app
from erp_rag.config import Settings
from erp_rag.llm import LLMError
from erp_rag.postgres import DatabaseError
from erp_rag.retrieval import Chunk, Hit, Retriever, load_chunks


def test_health_and_openapi_without_provider(kb):
    generator = Mock(side_effect=AssertionError("No API call expected"))
    with TestClient(create_app(settings=Settings(), knowledge_base=kb, generator=generator)) as client:
        assert client.get("/health").json() == {
            "status": "ok", "default_retriever": "tfidf", "loaded_retrievers": ["tfidf"]}
        assert client.get("/docs").status_code == 200
        schema = client.get("/openapi.json").json()
        assert "/ask" in schema["paths"] and "/health" in schema["paths"]
    generator.assert_not_called()


def test_chat_page_and_local_assets_without_provider(kb):
    generator = Mock(side_effect=AssertionError("Page must not call Groq"))
    with TestClient(create_app(settings=Settings(), knowledge_base=kb, generator=generator)) as client:
        page = client.get("/")
        assert page.status_code == 200 and "text/html" in page.headers["content-type"]
        assert 'id="question-form"' in page.text and 'lang="ru"' in page.text
        for asset in ("chat.js", "chat.css"):
            assert client.get("/static/" + asset).status_code == 200
        assert client.get("/static/%2e%2e/%2e%2e/.env").status_code == 404
    generator.assert_not_called()


def test_offline_retrieval_and_refusal_before_generation(kb):
    generator = Mock(side_effect=AssertionError("No API call expected"))
    with TestClient(create_app(settings=Settings(), knowledge_base=kb, generator=generator)) as client:
        result = client.post("/ask", json={"question": "Инвентаризация склада", "offline": True})
        assert result.status_code == 200
        data = result.json()
        assert data["mode"] == "retrieval" and data["answer"] is None
        assert data["sources"][0]["source"] == "inventory.txt"
        assert "/Users/" not in result.text
        refused = client.post("/ask", json={"question": "zzzzz qqqqq"})
        assert refused.status_code == 200
        assert refused.json()["refused"] and refused.json()["reason"] == "no_context"
        assert refused.json()["sources"] == []
    generator.assert_not_called()


@pytest.mark.parametrize("payload", [
    {}, {"question": ""}, {"question": "   "}, {"question": "x" * 2001},
    {"question": 123}, {"question": "Вопрос", "top_k": 0},
    {"question": "Вопрос", "top_k": True}, {"question": "Вопрос", "top_k": 11},
    {"question": "Вопрос", "retriever": "unknown"},
    {"question": "Вопрос", "min_score": -1},
    {"question": "Вопрос", "offline": "true"},
    {"question": "Вопрос", "api_key": "do-not-echo-secret"},
])
def test_invalid_requests_never_call_generator(kb, payload):
    generator = Mock()
    with TestClient(create_app(settings=Settings(), knowledge_base=kb, generator=generator)) as client:
        result = client.post("/ask", json=payload)
        assert result.status_code == 422
        assert result.json()["detail"]["code"] == "validation_error"
        assert "do-not-echo-secret" not in result.text
    generator.assert_not_called()


def test_malformed_json_and_nan_validation(kb):
    with TestClient(create_app(settings=Settings(), knowledge_base=kb)) as client:
        for body in ('{broken', '{"question":"Вопрос","min_score":NaN}'):
            result = client.post("/ask", content=body, headers={"Content-Type": "application/json"})
            assert result.status_code == 422


def test_generated_answer_and_sources(kb):
    generator = Mock(return_value=json.dumps({"answer": "Пересчитайте остатки. [S1]",
        "sources": ["S1"], "insufficient_context": False}))
    with TestClient(create_app(settings=Settings(), knowledge_base=kb, generator=generator)) as client:
        result = client.post("/ask", json={"question": "Инвентаризация склада", "top_k": 1})
        assert result.status_code == 200
        assert result.json()["answer"] == "Пересчитайте остатки. [S1]"
        assert result.json()["sources"][0]["id"] == "S1"
        assert result.json()["mode"] == "generation"
    generator.assert_called_once()


def test_invalid_model_output_is_502(kb):
    with TestClient(create_app(settings=Settings(), knowledge_base=kb, generator=lambda *args: "secret-invalid-output")) as client:
        result = client.post("/ask", json={"question": "Инвентаризация склада"})
        assert result.status_code == 502
        assert result.json()["detail"]["code"] == "generation_invalid_output"
        assert "secret-invalid-output" not in result.text


@pytest.mark.parametrize("status,code", [(429, "upstream_rate_limit"), (504, "llm_timeout"),
                                        (503, "llm_connection")])
def test_provider_errors_have_http_status(kb, status, code):
    generator = Mock(side_effect=LLMError("Безопасная ошибка Groq", status_code=status,
                                         code=code, retry_after="7" if status == 429 else None))
    with TestClient(create_app(settings=Settings(), knowledge_base=kb, generator=generator)) as client:
        result = client.post("/ask", json={"question": "Инвентаризация склада"})
        assert result.status_code == status
        assert result.json()["detail"]["code"] == code
        if status == 429:
            assert result.headers["retry-after"] == "7"


def test_backend_cache_and_unavailable_database(kb):
    def factory(name):
        if name == "tfidf":
            return Retriever(load_chunks(kb))
        raise DatabaseError("secret DSN must not be returned")

    factory_mock = Mock(side_effect=factory)
    with TestClient(create_app(settings=Settings(), knowledge_base=kb, retriever_factory=factory_mock)) as client:
        for _ in range(2):
            assert client.post("/ask", json={"question": "Инвентаризация", "offline": True}).status_code == 200
        assert factory_mock.call_count == 1
        result = client.post("/ask", json={"question": "Инвентаризация", "retriever": "pgvector", "offline": True})
        assert result.status_code == 503 and "secret" not in result.text


def test_dense_requires_explicit_generation_threshold_and_hybrid_scale(kb):
    with TestClient(create_app(settings=Settings(), knowledge_base=kb)) as client:
        for backend in ("semantic", "pgvector", "hybrid"):
            result = client.post("/ask", json={"question": "Инвентаризация", "retriever": backend})
            assert result.status_code == 422
            assert result.json()["detail"]["code"] == "threshold_required"
        result = client.post("/ask", json={"question": "Инвентаризация", "retriever": "hybrid",
                                          "offline": True, "min_score": 0.18})
        assert result.status_code == 422 and result.json()["detail"]["code"] == "rrf_threshold"


def test_unknown_exception_is_sanitized(kb):
    generator = Mock(side_effect=RuntimeError("secret internal failure"))
    with TestClient(create_app(settings=Settings(), knowledge_base=kb, generator=generator)) as client:
        result = client.post("/ask", json={"question": "Инвентаризация склада"})
        assert result.status_code == 500 and "secret" not in result.text
