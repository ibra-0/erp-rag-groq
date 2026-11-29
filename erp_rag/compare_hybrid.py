"""Compare TF-IDF, pgvector and RRF on the same immutable DB snapshot."""
import argparse
import json
import time
from pathlib import Path

from .compare import CASES, ranking_metrics
from .hybrid import HybridRetriever
from .postgres import DatabaseError, PgVectorRetriever
from .retrieval import Hit, Retriever
from .semantic import SemanticError

EXTRA_CASES = [
    ("Сколько дней хранятся резервные копии?", "training.txt", ["Копии хранятся 14 дней."]),
    ("Каким алгоритмом шифруются резервные копии?", None, []),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model", action="store_true")
    parser.add_argument("--collection", default="erp")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        dense = PgVectorRetriever(collection=args.collection, local_only=args.local_model)
        chunks = dense.load_chunks()
        sparse = Retriever(chunks)
        hybrid = HybridRetriever(sparse, dense)
        cases = CASES + EXTRA_CASES
        labels = []
        for _, source, anchors in cases:
            relevant = set()
            for anchor in anchors:
                matches = [c for c in chunks if c.source == source and anchor in c.text]
                if len(matches) != 1:
                    raise ValueError("Разметка не совпадает со снимком БД")
                relevant.update(matches)
            labels.append(relevant)
        dense.search("Проверка поиска")
        sparse.search("Проверка поиска")
        rows = []
        for (question, _, _), relevant in zip(cases, labels):
            row = {"question": question, "answerable": bool(relevant), "methods": {}}
            for name, backend, threshold in [("tfidf", sparse, 0.0), ("pgvector", dense, -1.0), ("hybrid", hybrid, 0.0)]:
                start = time.perf_counter()
                trace = None
                if name == "hybrid":
                    trace = hybrid.explain(question, top_k=3, min_score=threshold)
                    hits = [Hit(r.chunk, r.score) for r in trace]
                else:
                    hits = backend.search(question, top_k=3, min_score=threshold)
                elapsed = time.perf_counter() - start
                result = {
                    "score_type": "rrf" if name == "hybrid" else ("tfidf_blended_cosine" if name == "tfidf" else "cosine"),
                    "query_ms": round(elapsed * 1000, 3),
                    "metrics": ranking_metrics(hits, relevant),
                    "hits": [{"source": h.chunk.source, "line": h.chunk.start_line,
                              "score": h.score, "relevant": h.chunk in relevant,
                              "text": h.chunk.text} for h in hits],
                }
                if trace is not None:
                    for hit, detail in zip(result["hits"], trace):
                        hit["tfidf_rank"], hit["dense_rank"] = detail.ranks
                row["methods"][name] = result
            rows.append(row)

        def summarize(subset):
            summary = {}
            for method in ("tfidf", "pgvector", "hybrid"):
                values = [r["methods"][method]["metrics"] for r in subset if r["answerable"]]
                summary[method] = {metric: sum(v[metric] for v in values) / len(values)
                                   for metric in values[0]}
            return summary

        report = {
            "snapshot_id": dense.snapshot_id, "profile": dense.profile, "chunks": len(chunks),
            "parameters": {"candidate_k": 10, "rank_constant": 60, "top_k": 3},
            "answerable_queries": sum(r["answerable"] for r in rows),
            "unanswerable_queries": sum(not r["answerable"] for r in rows),
            "core_8_summary": summarize(rows[:len(CASES)]),
            "all_10_summary": summarize(rows), "queries": rows,
            "limitations": "Teaching diagnostic set, not held-out evaluation. Thresholds not calibrated; RRF scores are not probabilities or cosine scores. Groq not called.",
        }
        for row in rows:
            print("\n" + row["question"] + (" [нет ответа]" if not row["answerable"] else ""))
            for method, result in row["methods"].items():
                print(f"  {method} ({result['query_ms']:.1f} ms):")
                for hit in result["hits"]:
                    suffix = f" ranks={hit['tfidf_rank']}/{hit['dense_rank']}" if method == "hybrid" else ""
                    print(f"    {hit['source']}:L{hit['line']} score={hit['score']:.6f} relevant={hit['relevant']}{suffix}")
        print("\nМетрики на 7 вопросах с ответами (3 отрицательных отдельно):")
        print(json.dumps(report["all_10_summary"], ensure_ascii=False, indent=2))
        print("\nЭто ranking-эксперимент, отказы не откалиброваны.")
        if args.output:
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except (ValueError, OSError, SemanticError, DatabaseError) as exc:
        print("Ошибка сравнения: " + str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
