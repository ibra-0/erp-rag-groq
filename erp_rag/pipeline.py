from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

from .config import Settings
from .retrieval import Hit, Retriever

REFUSAL = "В базе знаний недостаточно контекста для надежного ответа. Уточните вопрос или добавьте документы."


@dataclass(frozen=True)
class Result:
    answer: str
    sources: tuple[tuple[str, Hit], ...] = ()
    refused: bool = False
    reason: str = ""


def validate_answer(raw: str, hits: list[Hit]) -> Result:
    """Fail closed on malformed output, unknown or missing source references."""
    def invalid(reason):
        return Result("Ответ Groq отклонён: " + reason, refused=True, reason="invalid_output")
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return invalid("модель вернула некорректный JSON.")
    if not isinstance(data, dict):
        return invalid("ожидался JSON-объект.")
    if data.get("insufficient_context") is True:
        return Result("Groq сообщил, что найденных фрагментов недостаточно для ответа.",
                      refused=True, reason="model_refusal")
    if data.get("insufficient_context") is not False:
        return invalid("поле insufficient_context отсутствует или имеет неверный тип.")
    answer, ids = data.get("answer"), data.get("sources")
    if not isinstance(answer, str) or not answer.strip() or not isinstance(ids, list):
        return invalid("неверный формат полей answer или sources.")
    if not ids or any(not isinstance(s, str) for s in ids):
        return invalid("нет допустимого списка источников.")
    allowed = {f"S{i}": hit for i, hit in enumerate(hits, 1)}
    if not set(ids).issubset(allowed):
        return invalid("модель указала неизвестные источники.")
    # Compare every square-bracket reference, not just the recognized IDs.
    cited = set(re.findall(r"\[([^\[\]\n]+)\]", answer))
    if not cited:
        # JSON mode may provide valid structured sources without inline markers.
        # Render only those IDs that we have verified against retrieved chunks.
        answer = answer.rstrip() + " " + " ".join(f"[{sid}]" for sid in dict.fromkeys(ids))
        cited = set(ids)
    if set(ids) != cited or not cited.issubset(allowed):
        return invalid("ссылки в ответе не совпадают с найденными источниками.")
    sources = tuple((sid, allowed[sid]) for sid in dict.fromkeys(ids))
    return Result(answer.strip(), sources)


def ask(question: str, retriever: Retriever, settings: Settings,
        generator: Callable[[Settings, str, list[Hit]], str]) -> Result:
    question = question.strip()
    if not question:
        raise ValueError("Вопрос не должен быть пустым")
    if len(question) > 2000:
        raise ValueError("Вопрос должен быть не длиннее 2000 символов")
    hits = retriever.search(question, settings.top_k, settings.min_score)
    if not hits:
        return Result(REFUSAL, refused=True, reason="no_context")
    return validate_answer(generator(settings, question, hits), hits)
