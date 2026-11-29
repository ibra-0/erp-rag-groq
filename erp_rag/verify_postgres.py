"""Explicit integration check: requires local E5 cache and PostgreSQL.

Run with python -m erp_rag.verify_postgres --output report.json.
"""
import argparse
import json
import math
from pathlib import Path
from uuid import uuid4

from .compare import CASES
from .config import ROOT
from .postgres import PgVectorRetriever, connection, ingest_chunks
from .retrieval import load_chunks
from .semantic import SemanticRetriever, load_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    chunks = load_chunks(ROOT / "knowledge_base")
    encoder = load_encoder(local_only=True)
    first = ingest_chunks(chunks, encoder)
    repeat = ingest_chunks(chunks, encoder)
    assert repeat["inserted"] == 0 and repeat["snapshot_id"] == first["snapshot_id"]
    memory = SemanticRetriever(chunks, encoder=encoder)
    database = PgVectorRetriever(local_only=True)
    results = []
    for question, _, _ in CASES:
        expected = memory.search(question, top_k=3, min_score=-1)
        actual = database.search(question, top_k=3, min_score=-1)
        assert [h.chunk for h in expected] == [h.chunk for h in actual], question
        assert all(math.isclose(a.score, b.score, abs_tol=1e-5) for a, b in zip(expected, actual))
        results.append({"question": question, "matched": True,
                        "max_score_difference": max(abs(a.score - b.score) for a, b in zip(expected, actual)),
                        "top_3": [{"source": h.chunk.source, "line": h.chunk.start_line,
                                   "score": h.score} for h in actual]})
    with connection() as conn:
        dimensions = conn.execute("SELECT DISTINCT vector_dims(embedding) FROM erp_rag_chunks WHERE snapshot_id=%s", (database.snapshot_id,)).fetchall()
        count = conn.execute("SELECT count(*) FROM erp_rag_chunks WHERE snapshot_id=%s", (database.snapshot_id,)).fetchone()[0]
    assert count == len(chunks) and dimensions == [(384,)]

    # Use an isolated, uniquely named collection to exercise updates and rollback.
    temporary = "verify-" + uuid4().hex
    try:
        original = ingest_chunks(chunks[:2], encoder, collection=temporary)
        changed = ingest_chunks(chunks[:1], encoder, collection=temporary)
        assert original["snapshot_id"] != changed["snapshot_id"]
        with connection() as conn:
            active = conn.execute("SELECT snapshot_id FROM erp_rag_snapshots WHERE collection=%s AND active", (temporary,)).fetchall()
            remaining = conn.execute("SELECT count(*) FROM erp_rag_chunks WHERE snapshot_id=%s", (changed["snapshot_id"],)).fetchone()[0]
        assert active == [(changed["snapshot_id"],)] and remaining == 1

        class BrokenEncoder:
            def __getitem__(self, index):
                return encoder[index]

            def encode(self, *args, **kwargs):
                raise RuntimeError("Simulated encoder failure")

        try:
            ingest_chunks(chunks[:3], BrokenEncoder(), collection=temporary)
        except RuntimeError as exc:
            assert str(exc) == "Simulated encoder failure"
        else:
            raise AssertionError("Expected an encoder failure")
        with connection() as conn:
            active = conn.execute("SELECT snapshot_id FROM erp_rag_snapshots WHERE collection=%s AND active", (temporary,)).fetchall()
        assert active == [(changed["snapshot_id"],)]
        restored = ingest_chunks(chunks[:2], encoder, collection=temporary)
        assert restored["reused"] and restored["snapshot_id"] == original["snapshot_id"]
    finally:
        # Delete only the temporary records created by this verification run.
        with connection() as conn:
            conn.execute("DELETE FROM erp_rag_chunks WHERE snapshot_id IN (SELECT snapshot_id FROM erp_rag_snapshots WHERE collection=%s)", (temporary,))
            conn.execute("DELETE FROM erp_rag_snapshots WHERE collection=%s", (temporary,))

    report = {"chunks": count, "dimensions": 384, "snapshot_id": database.snapshot_id,
              "profile": database.profile, "repeated_ingestion_inserted": repeat["inserted"],
              "update_switch_and_rollback_verified": True, "restoring_old_snapshot_verified": True,
              "queries": results, "groq_called": False}
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PASS: {count} chunks x 384; repeated ingest added 0 rows.")
    print(f"PASS: all {len(results)} queries match E5 in-memory top-3 (tolerance 1e-5).")
    print("PASS: snapshot switching, removal from active corpus, rollback and restoration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
