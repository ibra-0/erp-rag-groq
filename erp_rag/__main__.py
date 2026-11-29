from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .config import ROOT, Settings
from .llm import LLMError, generate, list_models
from .pipeline import REFUSAL, ask
from .retrieval import Retriever, load_chunks
from .semantic import SemanticError
from .postgres import DatabaseError


def print_source(sid, hit, directory, score_name="score"):
    chunk = hit.chunk
    target = (directory / chunk.source).resolve().as_uri()
    # Source URLs are constructed locally, never accepted from the model.
    print(f"[{sid}] [{chunk.source}:L{chunk.start_line}-L{chunk.end_line}]"
          f"({target}#L{chunk.start_line}) | {score_name}={hit.score:.6f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Учебный ERP RAG: TF-IDF + Groq")
    parser.add_argument("question", nargs="?", help="Без вопроса — интерактивный режим")
    parser.add_argument("--offline", action="store_true", help="Только поиск, без ключа и API")
    parser.add_argument("--list-models", action="store_true", help="Запросить доступные Groq model ID")
    parser.add_argument("--kb", type=Path, default=ROOT / "knowledge_base")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--retriever", choices=["tfidf", "semantic", "pgvector", "hybrid"], default="tfidf")
    parser.add_argument("--collection", default="erp", help="Коллекция pgvector")
    parser.add_argument("--local-model", action="store_true", help="E5 только из кэша, без загрузки из сети")
    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
        overrides = {}
        if args.top_k is not None:
            overrides["top_k"] = args.top_k
        if args.min_score is not None:
            overrides["min_score"] = args.min_score
        elif args.retriever in {"semantic", "pgvector", "hybrid"} and not args.list_models:
            if not args.offline:
                if args.retriever == "hybrid":
                    raise SemanticError("Для hybrid + Groq задайте --min-score явно в шкале RRF. Порог не откалиброван.")
                raise SemanticError("Для semantic + Groq задайте --min-score явно после анализа scores. Порог TF-IDF не переносится.")
            overrides["min_score"] = 0.0
        settings = replace(settings, **overrides)
        if args.list_models:
            if args.offline:
                raise ValueError("--list-models требует сеть; уберите --offline")
            print("\n".join(list_models(settings)))
            return 0
        if args.retriever == "hybrid":
            from .hybrid import HybridRetriever
            retriever = HybridRetriever.from_postgres(collection=args.collection, local_only=args.local_model)
            print("Hybrid: RRF (k=60), до 10 кандидатов от каждого поиска. RRF score не является cosine.", file=sys.stderr)
            if args.min_score is None:
                print("Исследовательский режим: порог RRF=0, отказы не откалиброваны.", file=sys.stderr)
        elif args.retriever == "pgvector":
            from .postgres import PgVectorRetriever
            retriever = PgVectorRetriever(collection=args.collection, local_only=args.local_model)
            if args.min_score is None:
                print("Исследовательский режим: порог 0, отказы по смыслу не откалиброваны.", file=sys.stderr)
        elif args.retriever == "semantic":
            chunks = load_chunks(args.kb)
            from .semantic import SemanticRetriever
            print("Semantic search: E5 на CPU. Первый запуск может загрузить модель (~450 МБ).", file=sys.stderr)
            retriever = SemanticRetriever(chunks, local_only=args.local_model)
            if args.min_score is None:
                print("Исследовательский режим: порог 0, отказы по смыслу не откалиброваны.", file=sys.stderr)
        else:
            retriever = Retriever(load_chunks(args.kb))

        def run(question):
            if not question.strip() or len(question) > 2000:
                raise ValueError("Введите вопрос длиной от 1 до 2000 символов")
            if args.offline:
                hits = retriever.search(question, settings.top_k, settings.min_score)
                print("Локальный поиск: фрагменты, без генерации LLM.")
                if not hits:
                    print(REFUSAL)
                for i, hit in enumerate(hits, 1):
                    print_source(f"S{i}", hit, args.kb, "rrf_score" if args.retriever == "hybrid" else "score")
                    print(hit.chunk.text + "\n")
            else:
                result = ask(question, retriever, settings, generate)
                print(result.answer)
                for sid, hit in result.sources:
                    print_source(sid, hit, args.kb, "rrf_score" if args.retriever == "hybrid" else "score")

        if args.question is not None:
            run(args.question)
        else:
            print("ERP RAG. /exit — выход. Каждый вопрос независим; история не отправляется.")
            while True:
                try:
                    question = input("Вы > ").strip()
                except EOFError:
                    break
                if question.lower() in {"/exit", "exit", "quit"}:
                    break
                if question:
                    run(question)
        return 0
    except (ValueError, OSError, UnicodeError, LLMError, SemanticError, DatabaseError) as exc:
        # Config errors from float/int must not echo environment values (secrets).
        message = str(exc) if isinstance(exc, (LLMError, SemanticError, DatabaseError)) else "Проверьте вопрос, параметры и UTF-8 файлы базы знаний."
        print(f"Ошибка: {message}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
