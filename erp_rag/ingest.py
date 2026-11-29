"""Load ERP chunks and E5 embeddings into a versioned PostgreSQL snapshot."""
import argparse
import json
from pathlib import Path

from .config import ROOT
from .postgres import DatabaseError, ingest_chunks
from .retrieval import load_chunks
from .semantic import SemanticError, load_encoder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model", action="store_true")
    parser.add_argument("--collection", default="erp")
    parser.add_argument("--kb", type=Path, default=ROOT / "knowledge_base")
    args = parser.parse_args(argv)
    try:
        chunks = load_chunks(args.kb)
        encoder = load_encoder(local_only=args.local_model)
        result = ingest_chunks(chunks, encoder, collection=args.collection)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, SemanticError, DatabaseError) as exc:
        print("Ошибка загрузки: " + str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
