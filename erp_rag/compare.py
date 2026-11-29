"""Run: python -m erp_rag.compare --local-model --output comparison.json

Ranking experiment, not threshold calibration or proof of production quality.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import ROOT
from .retrieval import Retriever, load_chunks
from .semantic import MODEL_ID, SemanticError, SemanticRetriever

# Expected chunks selected BEFORE running either retrieval method.
# Anchors avoid source line numbers changing when the files are edited.
CASES = [
    ("Как провести инвентаризацию склада?", "inventory.txt", ["Как провести инвентаризацию", "После согласования"]),
    ("Что делать, если после пересчёта товара оказалось меньше?", "inventory.txt", ["После согласования"]),
    ("Кто согласовывает скидку свыше 5 процентов?", "sales.txt", ["Скидка покупателю"]),
    ("Когда создаётся резервная копия?", "training.txt", ["резервная копия"]),
    ("Кто отвечает за бэкапы?", "training.txt", ["резервная копия"]),
    ("Можно изменить документ за прошлый закрытый месяц?", "finance.txt", ["Закрытый период"]),
    ("В каком облачном регионе хранятся резервные копии?", None, []),
    ("Какова температура на Марсе?", None, []),
]


def ranking_metrics(hits, relevant):
    """Only for answerable queries; no division by an empty relevance set."""
    if not relevant:
        return None
    retrieved = [hit.chunk for hit in hits]
    first_rank = next((i for i, c in enumerate(retrieved, 1) if c in relevant), None)
    return {
        "recall_at_1": len(set(retrieved[:1]) & relevant) / len(relevant),
        "recall_at_3": len(set(retrieved[:3]) & relevant) / len(relevant),
        "hit_at_3": int(bool(set(retrieved[:3]) & relevant)),
        "reciprocal_rank_at_3": 1 / first_rank if first_rank else 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        chunks = load_chunks(ROOT / "knowledge_base")
        relevant_sets = []
        for _, source, anchors in CASES:
            relevant = set()
            for anchor in anchors:
                matches = [c for c in chunks if c.source == source and anchor in c.text]
                if len(matches) != 1:
                    raise ValueError("Разметка не совпадает с базой; проверьте CASES")
                relevant.update(matches)
            relevant_sets.append(relevant)
        start = time.perf_counter()
        tfidf = Retriever(chunks)
        tfidf_build = time.perf_counter() - start
        start = time.perf_counter()
        semantic = SemanticRetriever(chunks, local_only=args.local_model)
        semantic_build = time.perf_counter() - start
        # Warm both query paths before measuring per-query latency.
        tfidf.search("Проверка поиска")
        semantic.search("Проверка поиска")
        rows = []
        for (question, _, _), relevant in zip(CASES, relevant_sets):
            row = {"question": question, "answerable": bool(relevant), "methods": {}}
            for name, retriever, threshold in [("tfidf", tfidf, 0.0), ("semantic", semantic, -1.0)]:
                start = time.perf_counter()
                hits = retriever.search(question, top_k=3, min_score=threshold)
                duration = time.perf_counter() - start
                row["methods"][name] = {
                    "query_ms": round(duration * 1000, 3),
                    "metrics": ranking_metrics(hits, relevant),
                    "hits": [{"source": h.chunk.source, "line": h.chunk.start_line,
                              "score": round(h.score, 6), "relevant": h.chunk in relevant,
                              "text": h.chunk.text} for h in hits],
                }
            rows.append(row)
        summary = {}
        for method in ("tfidf", "semantic"):
            measured = [r["methods"][method]["metrics"] for r in rows if r["answerable"]]
            summary[method] = {metric: sum(m[metric] for m in measured) / len(measured)
                               for metric in measured[0]}
        report = {
            "model": MODEL_ID, "chunks": len(chunks),
            "embedding_shape": list(semantic.embeddings.shape),
            "build_seconds": {"tfidf": tfidf_build, "semantic_including_model_load": semantic_build},
            "note": "8-query teaching set: ranking only, no calibrated rejection threshold. Scores across methods are incomparable.",
            "summary_answerable_only": summary, "queries": rows,
        }
        for row in rows:
            print("\n" + row["question"] + (" [нет ответа в базе]" if not row["answerable"] else ""))
            for method, result in row["methods"].items():
                print(f"  {method}: {result['query_ms']:.1f} ms")
                for h in result["hits"]:
                    print(f"    {h['source']}:L{h['line']} score={h['score']:.3f} relevant={h['relevant']}")
        print("\nМетрики на 6 вопросах с ответами:")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("\nОтрицательные вопросы показаны отдельно. Порог отказа ещё не откалиброван.")
        if args.output:
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except (ValueError, OSError, SemanticError) as exc:
        print("Не удалось выполнить сравнение: " + str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
