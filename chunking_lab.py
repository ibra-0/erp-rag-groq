from erp_rag.config import ROOT
from erp_rag.retrieval import Chunk, Retriever, load_chunks

kb = ROOT / "knowledge_base"

# Вариант 1: каждый файл целиком становится одним chunk
whole_documents = []

for path in sorted(kb.glob("*.txt")):
    text = path.read_text(encoding="utf-8")

    whole_documents.append(
        Chunk(
            source=path.name,
            start_line=1,
            end_line=len(text.splitlines()),
            text=text,
        )
    )

# Вариант 2: существующее разбиение по абзацам
paragraphs = load_chunks(kb)

question = "Какие шаги выполнить для инвентаризации склада?"

variants = [
    ("Целые документы", whole_documents),
    ("Абзацы", paragraphs),
]

for name, chunks in variants:
    retriever = Retriever(chunks)
    hits = retriever.search(question, top_k=2, min_score=0.0)

    print(f"\n=== {name} ===")
    print("Всего фрагментов в базе:", len(chunks))
    print("Символов в найденном контексте:",
          sum(len(hit.chunk.text) for hit in hits))

    for position, hit in enumerate(hits, start=1):
        print(f"\n{position}. {hit.chunk.source}")
        print(hit.chunk.text)