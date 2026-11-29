"""Local HTTP API. Run: python -m uvicorn erp_rag.api:app --host 127.0.0.1 --port 8000."""
from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .config import ROOT, Settings
from .llm import LLMError, generate
from .pipeline import ask
from .postgres import DatabaseError
from .retrieval import Retriever, load_chunks
from .semantic import SemanticError

BackendName = Literal["tfidf", "semantic", "pgvector", "hybrid"]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(strict=True, min_length=1, max_length=2000,
                          description="Вопрос по учебной ERP-базе")
    retriever: BackendName = "tfidf"
    top_k: Optional[int] = Field(default=None, strict=True, ge=1, le=10)
    min_score: Optional[float] = Field(default=None, strict=True, ge=0, le=1, allow_inf_nan=False)
    offline: bool = Field(default=False, strict=True, description="Только поиск, без вызова Groq")


class Source(BaseModel):
    id: str
    source: str
    start_line: int
    end_line: int
    score: float
    text: str


class AskResponse(BaseModel):
    mode: Literal["retrieval", "generation"]
    retriever: BackendName
    score_type: str
    min_score: float
    answer: Optional[str]
    refused: bool
    reason: Optional[str]
    sources: list[Source]
    elapsed_ms: float
    snapshot_id: Optional[str]


def api_error(status, code, message):
    return HTTPException(status_code=status, detail={"code": code, "message": message})


class Runtime:
    def __init__(self, settings, knowledge_base, generator, retriever_factory):
        self.settings = settings
        self.knowledge_base = knowledge_base
        self.generator = generator
        self.retriever_factory = retriever_factory
        self.backends = {}
        self.lock = threading.Lock()

    def backend(self, name):
        # One lazy initialization per backend, protected from simultaneous first requests.
        with self.lock:
            if name not in self.backends:
                if self.retriever_factory:
                    backend = self.retriever_factory(name)
                elif name == "tfidf":
                    backend = Retriever(load_chunks(self.knowledge_base))
                elif name == "semantic":
                    from .semantic import SemanticRetriever
                    backend = SemanticRetriever(load_chunks(self.knowledge_base), local_only=True)
                elif name == "pgvector":
                    from .postgres import PgVectorRetriever
                    backend = PgVectorRetriever(local_only=True)
                else:
                    from .hybrid import HybridRetriever
                    backend = HybridRetriever.from_postgres(local_only=True)
                self.backends[name] = backend
            return self.backends[name]


def create_app(*, settings=None, knowledge_base=ROOT / "knowledge_base",
               generator=generate, retriever_factory=None):
    """Dependencies can be replaced in tests without network or provider calls."""
    @asynccontextmanager
    async def lifespan(app):
        try:
            effective = settings if settings is not None else Settings.from_env()
        except ValueError:
            raise RuntimeError("Некорректные настройки RAG в окружении или .env") from None
        app.state.runtime = Runtime(effective, Path(knowledge_base), generator, retriever_factory)
        app.state.runtime.backend("tfidf")
        yield
        app.state.runtime.backends.clear()

    app = FastAPI(
        title="ERP RAG — учебный API", version="0.1.0", lifespan=lifespan,
        description="Локальный RAG. offline=true проверяет поиск без Groq. Dense/RRF пороги требуют отдельной настройки.",
    )
    web = Path(__file__).resolve().parent / "web"
    app.mount("/static", StaticFiles(directory=web / "assets"), name="static")

    @app.get("/", include_in_schema=False)
    def chat_page():
        return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Exclude submitted input values: they may contain accidentally pasted secrets.
        errors = [{"loc": list(e["loc"]), "type": e["type"], "message": e["msg"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": {
            "code": "validation_error", "message": "Проверьте JSON и поля запроса.", "errors": errors}})

    @app.get("/health", tags=["service"])
    def health(request: Request):
        runtime = request.app.state.runtime
        with runtime.lock:
            loaded = sorted(runtime.backends)
        return {"status": "ok", "default_retriever": "tfidf", "loaded_retrievers": loaded}

    @app.post("/ask", response_model=AskResponse, tags=["rag"])
    def ask_endpoint(payload: AskRequest, request: Request):
        # Sync handler runs in FastAPI's thread pool: SDK/SQL calls do not block the event loop.
        started = time.perf_counter()
        runtime = request.app.state.runtime
        threshold = payload.min_score
        if threshold is None:
            if payload.retriever == "tfidf":
                threshold = runtime.settings.min_score
            elif payload.offline:
                threshold = 0.0
            else:
                raise api_error(422, "threshold_required", "Для dense/hybrid с Groq задайте min_score явно; порог TF-IDF не переносится.")
        if payload.retriever == "hybrid" and threshold > 2 / 61:
            raise api_error(422, "rrf_threshold", "Для текущего RRF максимальный score равен 2/61 ≈ 0.032787.")
        effective = replace(runtime.settings, top_k=payload.top_k if payload.top_k is not None else runtime.settings.top_k,
                            min_score=threshold)
        try:
            backend = runtime.backend(payload.retriever)
            if payload.offline:
                hits = backend.search(payload.question, effective.top_k, effective.min_score)
                pairs = [(f"S{i}", hit) for i, hit in enumerate(hits, 1)]
                answer, refused, reason = None, not bool(hits), None if hits else "no_context"
            else:
                result = ask(payload.question, backend, effective, runtime.generator)
                if result.reason == "invalid_output":
                    raise api_error(502, "generation_invalid_output", result.answer)
                pairs = result.sources
                answer, refused, reason = result.answer, result.refused, result.reason or None
        except LLMError as exc:
            headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}, headers=headers) from None
        except (DatabaseError, SemanticError):
            raise api_error(503, "retriever_unavailable", "Поиск недоступен. Проверьте зависимости, кэш модели и PostgreSQL.") from None
        except (OSError, ValueError):
            raise api_error(503, "knowledge_base_unavailable", "Не удалось обработать базу знаний.") from None
        except HTTPException:
            raise
        except Exception:
            raise api_error(500, "internal_error", "Внутренняя ошибка сервиса.") from None
        snapshot = getattr(backend, "snapshot_id", None)
        if payload.retriever == "hybrid":
            snapshot = getattr(backend.dense, "snapshot_id", None)
        return AskResponse(
            mode="retrieval" if payload.offline else "generation", retriever=payload.retriever,
            score_type={"tfidf": "tfidf_blended_cosine", "hybrid": "rrf"}.get(payload.retriever, "cosine"),
            min_score=threshold, answer=answer, refused=refused, reason=reason,
            sources=[Source(id=sid, source=h.chunk.source, start_line=h.chunk.start_line,
                            end_line=h.chunk.end_line, score=h.score, text=h.chunk.text) for sid, h in pairs],
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3), snapshot_id=snapshot,
        )

    return app


app = create_app()
