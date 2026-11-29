import json

import httpx
import pytest
from openai import OpenAI

from erp_rag.config import BASE_URL, Settings
from erp_rag.llm import LLMError, complete, make_client
from erp_rag.retrieval import Retriever, load_chunks


def response_body(content, finish="stop"):
    return {"id": "test", "object": "chat.completion", "created": 0,
            "model": "openai/gpt-oss-20b", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content},
                 "finish_reason": finish}]}


def test_openai_compatible_http_request(kb):
    hits = Retriever(load_chunks(kb)).search("Инвентаризация склада")
    expected = '{"answer":"Пересчитайте остатки [S1]","sources":["S1"],"insufficient_context":false}'

    def handler(request):
        assert str(request.url) == BASE_URL + "/chat/completions"
        assert request.method == "POST"
        assert request.headers["Authorization"] == "Bearer test-only-key"
        data = json.loads(request.content)
        assert data["model"] == "openai/gpt-oss-20b"
        assert data["max_completion_tokens"] == 1200
        assert data["response_format"] == {"type": "json_object"}
        assert data["include_reasoning"] is False
        assert data["reasoning_effort"] == "low"
        assert len(data["messages"]) == 1
        assert data["messages"][0]["role"] == "user"
        prompt = data["messages"][0]["content"]
        assert "Используй ТОЛЬКО факты" in prompt
        context = json.loads(prompt.split("Вопрос и контекст (JSON):\n", 1)[1])
        assert context["question"] == "Инвентаризация склада"
        assert context["context"][0]["text"] == hits[0].chunk.text
        assert context["context"][0]["id"] == "S1"
        return httpx.Response(200, json=response_body(expected))

    with OpenAI(api_key="test-only-key", base_url=BASE_URL, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
        assert complete(client, Settings(), "Инвентаризация склада", hits) == expected


@pytest.mark.parametrize("status,match", [(400, "400"), (401, "401"), (403, "403"),
                                         (404, "404"), (429, "7 сек"), (500, "сервиса")])
def test_api_errors_are_safe_and_not_retried(kb, status, match):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, headers={"retry-after": "7"},
                              json={"error": {"message": "secret-provider-body", "type": "test"}})

    with OpenAI(api_key="test-secret-key", base_url=BASE_URL, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
        with pytest.raises(LLMError, match=match) as exc:
            complete(client, Settings(), "вопрос", [])
    assert "secret" not in str(exc.value)
    assert len(calls) == 1


def test_timeout_is_safe():
    def handler(request):
        raise httpx.ReadTimeout("secret transport details", request=request)

    with OpenAI(api_key="test-only-key", base_url=BASE_URL, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
        with pytest.raises(LLMError, match="тайм-аут"):
            complete(client, Settings(), "вопрос", [])


@pytest.mark.parametrize("content,finish", [(None, "stop"), ("", "stop"), ("{}", "length")])
def test_empty_or_truncated_generation_is_rejected(content, finish):
    with OpenAI(api_key="test-only-key", base_url=BASE_URL, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=response_body(content, finish))))) as client:
        with pytest.raises(LLMError):
            complete(client, Settings(), "вопрос", [])


def test_key_is_required_and_not_in_repr():
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        make_client(Settings())
    assert "secret" not in repr(Settings(api_key="secret"))
