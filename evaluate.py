from eval_dataset import eval_cases
from erp_rag.config import ROOT
from erp_rag.retrieval import Retriever, load_chunks


def find_relevant_rank(hits, evidence):
    """Возвращает позицию первого релевантного фрагмента."""
    for position, hit in enumerate(hits, start=1):
        for expected in evidence:
            source_matches = hit.chunk.source == expected["source"]
            text_matches = expected["anchor"] in hit.chunk.text

            if source_matches and text_matches:
                return position

    return None


chunks = load_chunks(ROOT / "knowledge_base")
retriever = Retriever(chunks)

hit_scores = []
rr_scores = []

for case in eval_cases:
    # Вопросы без ответа оценим отдельно
    if not case["answerable"]:
        continue

    hits = retriever.search(
        case["question"],
        top_k=3,
        min_score=0.18,
    )

    rank = find_relevant_rank(hits, case["evidence"])

    hit_at_3 = int(rank is not None)
    rr_at_3 = 1 / rank if rank is not None else 0.0

    hit_scores.append(hit_at_3)
    rr_scores.append(rr_at_3)

    print("\nВопрос:", case["question"])
    print("Первое релевантное место:", rank)
    print("Hit@3:", hit_at_3)
    print(f"RR@3: {rr_at_3:.3f}")

if rr_scores:
    mean_hit_at_3 = sum(hit_scores) / len(hit_scores)
    mrr_at_3 = sum(rr_scores) / len(rr_scores)

    print("\nВопросов с ответами:", len(rr_scores))
    print(f"Средний Hit@3: {mean_hit_at_3:.3f}")
    print(f"MRR@3: {mrr_at_3:.3f}")
else:
    print("В наборе нет вопросов с ответами.")

print("\nПроверка вопросов без ответа:")

print("\nПроверка вопросов без ответа:")

unanswerable_count = 0
stopped_count = 0

for case in eval_cases:
    if case["answerable"]:
        continue

    unanswerable_count += 1

    hits = retriever.search(
        case["question"],
        top_k=3,
        min_score=0.18,
    )

    stopped = not hits
    stopped_count += int(stopped)

    print("\nВопрос:", case["question"])
    print("Остановлен до вызова LLM:", stopped)

    if hits:
        print("Первый источник:", hits[0].chunk.source)
        print(f"Score: {hits[0].score:.3f}")

if unanswerable_count:
    rejection_rate = stopped_count / unanswerable_count

    print("\nВопросов без ответа:", unanswerable_count)
    print("Остановлено:", stopped_count)
    print(f"Доля корректных остановок: {rejection_rate:.1%}")