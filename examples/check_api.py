"""Explicit smoke check against a running local server; --live calls Groq once."""
import argparse
import json
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--all-retrievers", action="store_true",
                        help="Also check semantic and hybrid (requires cached E5 and ingestion)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {}
    with httpx.Client(base_url=args.base_url, timeout=90, trust_env=False) as client:
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["status"] == "ok"
        report["health"] = health.json()
        page = client.get("/")
        assert page.status_code == 200 and "<title>" in page.text
        for asset in ("chat.css", "chat.js"):
            assert client.get("/static/" + asset).status_code == 200
        report["web_status"] = page.status_code
        docs = client.get("/docs")
        assert docs.status_code == 200 and "swagger-ui" in docs.text
        schema = client.get("/openapi.json")
        assert schema.status_code == 200 and "/ask" in schema.json()["paths"]
        report["docs_status"] = docs.status_code
        backends = ("tfidf", "semantic", "pgvector", "hybrid") if args.all_retrievers else ("tfidf", "pgvector")
        for backend in backends:
            result = client.post("/ask", json={"question": "Когда создаётся резервная копия?",
                                               "retriever": backend, "offline": True, "top_k": 1})
            assert result.status_code == 200, (backend, result.status_code, result.text)
            data = result.json()
            assert data["mode"] == "retrieval" and data["answer"] is None
            assert data["sources"][0]["source"] == "training.txt"
            report[backend + "_offline"] = data
        invalid = client.post("/ask", json={"question": "   "})
        assert invalid.status_code == 422
        report["invalid_question_status"] = invalid.status_code
        no_context = client.post("/ask", json={"question": "zzzzzz qqqqqq"})
        assert no_context.status_code == 200 and no_context.json()["reason"] == "no_context"
        report["no_context"] = no_context.json()
        if args.live:
            result = client.post("/ask", json={"question": "Когда создаётся резервная копия?", "top_k": 1})
            assert result.status_code == 200, (result.status_code, result.text)
            data = result.json()
            assert data["mode"] == "generation" and not data["refused"], data
            assert "23:00" in data["answer"] and data["sources"][0]["source"] == "training.txt"
            report["live_groq"] = data
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS: chat, assets, /health, /docs, /openapi.json, " + ", ".join(backends) + ", 422 and no-context refusal.")
    if args.live:
        print("PASS: real Groq answer with training.txt source: " + report["live_groq"]["answer"])


if __name__ == "__main__":
    main()
