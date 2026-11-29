"""Compare top-3 before and after reranking the same top-10 candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median

import numpy as np

from .compare import CASES, ranking_metrics
from .compare_hybrid import EXTRA_CASES
from .config import ROOT
from .retrieval import Hit, Retriever, load_chunks
from .semantic import MODEL_CACHE, MODEL_ID, SemanticRetriever, load_encoder

RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
DENSE_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CANDIDATE_K = 10
TOP_K = 3
REPEATS = 3


def rerank(question, candidates, model):
    if not candidates:
        return []
    scores = np.asarray(model.predict(
        [(question, hit.chunk.text) for hit in candidates],
        batch_size=8, show_progress_bar=False,
    ))
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise ValueError("Reranker должен вернуть один конечный score на кандидата")
    # Stable sort preserves the original order for ties.
    hits = [Hit(candidate.chunk, float(score)) for candidate, score in zip(candidates, scores)]
    return sorted(hits, key=lambda hit: -hit.score)


def describe(hits, relevant):
    return [
        {"source": h.chunk.source, "line": h.chunk.start_line,
         "score": h.score, "relevant": h.chunk in relevant}
        for h in hits
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model", action="store_true", help="Use cached models only")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    from sentence_transformers import CrossEncoder

    chunks = load_chunks(ROOT / "knowledge_base")
    try:
        reranker = CrossEncoder(
            RERANKER, revision=REVISION, device="cpu", max_length=512,
            cache_dir=str(MODEL_CACHE), local_files_only=args.local_model,
            trust_remote_code=False, automodel_args={"use_safetensors": True},
        )
    except OSError:
        message = (
            "Reranker недоступен в кеше. Для первой загрузки запустите без --local-model."
            if args.local_model else "Не удалось загрузить reranker. Проверьте доступ к Hugging Face."
        )
        print(message, file=sys.stderr)
        return 2
    encoder = load_encoder(local_only=args.local_model, revision=DENSE_REVISION)
    dense = SemanticRetriever(chunks, encoder=encoder)
    engines = {"tfidf": (Retriever(chunks), 0.0), "e5": (dense, -1.0)}
    for retriever, threshold in engines.values():
        warm = retriever.search("Проверка поиска", top_k=CANDIDATE_K, min_score=threshold)
        rerank("Проверка поиска", warm, reranker)

    rows = []
    for question, source, anchors in CASES + EXTRA_CASES:
        relevant = set()
        for anchor in anchors:
            matches = [chunk for chunk in chunks if chunk.source == source and anchor in chunk.text]
            if len(matches) != 1:
                raise ValueError("Разметка не совпадает с базой")
            relevant.add(matches[0])
        row = {"question": question, "answerable": bool(relevant), "engines": {}}
        for name, (retriever, threshold) in engines.items():
            search_ms, total_ms = [], []
            for _ in range(REPEATS):
                start = time.perf_counter()
                candidates = retriever.search(question, top_k=CANDIDATE_K, min_score=threshold)
                after_search = time.perf_counter()
                reordered = rerank(question, candidates, reranker)
                search_ms.append((after_search - start) * 1000)
                total_ms.append((time.perf_counter() - start) * 1000)
            baseline = candidates[:TOP_K]
            reranked = reordered[:TOP_K]
            row["engines"][name] = {
                "candidate_recall_at_10": (
                    len({hit.chunk for hit in candidates} & relevant) / len(relevant)
                    if relevant else None
                ),
                "candidates": describe(candidates, relevant),
                "baseline": {"metrics": ranking_metrics(baseline, relevant),
                             "median_ms": median(search_ms), "hits": describe(baseline, relevant)},
                "reranked": {"metrics": ranking_metrics(reranked, relevant),
                             "median_ms": median(total_ms), "hits": describe(reranked, relevant)},
            }
        rows.append(row)

    summary = {}
    candidate_recall = {}
    for name in engines:
        candidate_recall[name] = mean(
            row["engines"][name]["candidate_recall_at_10"]
            for row in rows if row["answerable"]
        )
        for stage in ("baseline", "reranked"):
            results = [row["engines"][name][stage] for row in rows]
            answerable = [result["metrics"] for result in results if result["metrics"] is not None]
            summary[f"{name}_{stage}"] = {
                "recall_at_3": mean(m["recall_at_3"] for m in answerable),
                "mrr_at_3": mean(m["reciprocal_rank_at_3"] for m in answerable),
                "median_query_ms": median(result["median_ms"] for result in results),
            }

    report = {
        "reranker": RERANKER, "reranker_revision": REVISION, "dense_model": MODEL_ID,
        "dense_revision": DENSE_REVISION,
        "candidate_k": CANDIDATE_K, "top_k": TOP_K, "repeats": REPEATS, "chunks": len(chunks),
        "answerable": sum(row["answerable"] for row in rows), "questions": len(rows),
        "corpus_sha256": hashlib.sha256(json.dumps(
            [asdict(chunk) for chunk in chunks], ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")).hexdigest(),
        "environment": {
            "device": "cpu", "system": platform.system(), "arch": platform.machine(),
            "python": platform.python_version(),
            "packages": {name: version(name) for name in (
                "torch", "sentence-transformers", "transformers", "scikit-learn",
            )},
        },
        "groq_called": False, "candidate_recall_at_10": candidate_recall,
        "summary": summary, "queries": rows,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
