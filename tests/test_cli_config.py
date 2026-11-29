import pytest

from erp_rag import __main__ as cli
from erp_rag import config
from erp_rag.config import Settings


@pytest.fixture
def clean_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    for key in ("GROQ_API_KEY", "GROQ_MODEL", "RAG_TOP_K", "RAG_MIN_SCORE",
                "RAG_MAX_COMPLETION_TOKENS", "RAG_TIMEOUT_SECONDS"):
        monkeypatch.delenv(key, raising=False)


def test_dotenv_does_not_override_shell(clean_settings, monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("GROQ_API_KEY=from-file\nRAG_TOP_K=2\n", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "from-shell")
    settings = Settings.from_env()
    assert settings.api_key == "from-shell" and settings.top_k == 2


@pytest.mark.parametrize("kwargs", [
    {"top_k": 0}, {"top_k": 11}, {"min_score": -1}, {"min_score": 2},
    {"min_score": float("nan")}, {"timeout_seconds": float("inf")},
    {"max_completion_tokens": 0}, {"model": ""},
])
def test_settings_validation(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_offline_cli_never_generates(clean_settings, kb, monkeypatch, capsys):
    def forbidden(*args):
        raise AssertionError("offline mode must not call LLM")

    monkeypatch.setattr(cli, "generate", forbidden)
    assert cli.main(["Инвентаризация склада", "--offline", "--kb", str(kb), "--top-k", "1"]) == 0
    output = capsys.readouterr().out
    assert "inventory.txt:L1-L2" in output and "file://" in output
    assert "без генерации" in output


def test_online_refusal_without_key(clean_settings, kb, capsys):
    assert cli.main(["Космические единороги", "--kb", str(kb)]) == 0
    assert "недостаточно контекста" in capsys.readouterr().out


def test_missing_key_and_invalid_config(clean_settings, kb, monkeypatch, capsys):
    assert cli.main(["Инвентаризация склада", "--kb", str(kb)]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("RAG_TOP_K", "secret-value")
    assert cli.main(["Инвентаризация склада", "--offline", "--kb", str(kb)]) == 2
    assert "secret-value" not in capsys.readouterr().err


def test_interactive_exit(clean_settings, kb, monkeypatch, capsys):
    lines = iter(["Инвентаризация склада", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    assert cli.main(["--offline", "--kb", str(kb)]) == 0
    assert "inventory.txt" in capsys.readouterr().out


def test_semantic_online_requires_its_own_threshold(clean_settings, kb, capsys):
    assert cli.main(["Инвентаризация", "--kb", str(kb), "--retriever", "semantic"]) == 2
    assert "Порог TF-IDF не переносится" in capsys.readouterr().err


def test_pgvector_cli_uses_database_backend(clean_settings, kb, monkeypatch, capsys):
    from unittest.mock import Mock
    from erp_rag import postgres
    from erp_rag.retrieval import Chunk, Hit

    backend = Mock()
    backend.search.return_value = [Hit(Chunk("inventory.txt", 1, 2, "Из базы PostgreSQL"), 0.9)]
    factory = Mock(return_value=backend)
    monkeypatch.setattr(postgres, "PgVectorRetriever", factory)
    assert cli.main(["Инвентаризация", "--offline", "--retriever", "pgvector", "--local-model", "--kb", str(kb)]) == 0
    factory.assert_called_once_with(collection="erp", local_only=True)
    backend.search.assert_called_once_with("Инвентаризация", 3, 0.0)
    assert "Из базы PostgreSQL" in capsys.readouterr().out


def test_pgvector_online_requires_its_own_threshold(clean_settings, capsys):
    assert cli.main(["Инвентаризация", "--retriever", "pgvector"]) == 2
    assert "Порог TF-IDF не переносится" in capsys.readouterr().err


def test_hybrid_cli_uses_rrf_scale(clean_settings, kb, monkeypatch, capsys):
    from unittest.mock import Mock
    from erp_rag.hybrid import HybridRetriever
    from erp_rag.retrieval import Chunk, Hit

    backend = Mock()
    backend.search.return_value = [Hit(Chunk("inventory.txt", 1, 2, "Гибридный результат"), 2 / 61)]
    factory = Mock(return_value=backend)
    monkeypatch.setattr(HybridRetriever, "from_postgres", factory)
    assert cli.main(["Инвентаризация", "--offline", "--retriever", "hybrid", "--local-model", "--kb", str(kb)]) == 0
    factory.assert_called_once_with(collection="erp", local_only=True)
    backend.search.assert_called_once_with("Инвентаризация", 3, 0.0)
    assert "rrf_score=0.032787" in capsys.readouterr().out


def test_hybrid_online_requires_explicit_rrf_threshold(clean_settings, capsys):
    assert cli.main(["Инвентаризация", "--retriever", "hybrid"]) == 2
    assert "шкале RRF" in capsys.readouterr().err
