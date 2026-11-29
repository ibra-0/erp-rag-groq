from erp_rag.postgres import snapshot_fingerprint
from erp_rag.retrieval import Chunk


def test_snapshot_changes_when_content_provenance_or_model_changes():
    original = Chunk("a.txt", 1, 1, "Исходный текст")
    profile = {"model": "e5", "revision": "one"}
    first = snapshot_fingerprint([original], profile, "erp")
    assert first == snapshot_fingerprint([original], dict(profile), "erp")
    alternatives = [
        ([Chunk("a.txt", 1, 1, "Новый текст")], profile, "erp"),
        ([Chunk("a.txt", 2, 2, "Исходный текст")], profile, "erp"),
        ([original], {"model": "e5", "revision": "two"}, "erp"),
        ([original], profile, "other"),
    ]
    assert all(snapshot_fingerprint(*args) != first for args in alternatives)
