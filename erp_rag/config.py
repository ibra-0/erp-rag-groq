from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://api.groq.com/openai/v1"


@dataclass(frozen=True)
class Settings:
    api_key: str = field(default="", repr=False)
    model: str = "openai/gpt-oss-20b"
    top_k: int = 3
    min_score: float = 0.18
    max_completion_tokens: int = 1200
    timeout_seconds: float = 30.0

    def __post_init__(self):
        if not 1 <= self.top_k <= 10:
            raise ValueError("top-k должен быть от 1 до 10")
        if not math.isfinite(self.min_score) or not 0 <= self.min_score <= 1:
            raise ValueError("min-score должен быть от 0 до 1")
        if not 128 <= self.max_completion_tokens <= 4096:
            raise ValueError("max-completion-tokens должен быть от 128 до 4096")
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 120:
            raise ValueError("timeout должен быть больше 0 и не больше 120 секунд")
        if not self.model.strip():
            raise ValueError("GROQ_MODEL не должен быть пустым")

    @classmethod
    def from_env(cls):
        # Read only this project's .env; shell variables take precedence.
        load_dotenv(ROOT / ".env", override=False)
        return cls(
            api_key=os.getenv("GROQ_API_KEY", "").strip(),
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
            top_k=int(os.getenv("RAG_TOP_K", "3")),
            min_score=float(os.getenv("RAG_MIN_SCORE", "0.18")),
            max_completion_tokens=int(os.getenv("RAG_MAX_COMPLETION_TOKENS", "1200")),
            timeout_seconds=float(os.getenv("RAG_TIMEOUT_SECONDS", "30")),
        )
