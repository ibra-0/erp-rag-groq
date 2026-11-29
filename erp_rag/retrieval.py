from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Minimal Russian stop-list, not morphology. See limitations in README.
STOP_WORDS = "а без в во вы где да для до его ее и из или как к на не но о об от по при с со у что это я".split()


def normalize(text: str) -> str:
    words = re.findall(r"\w+", text.lower().replace("ё", "е"))
    return " ".join(word for word in words if word not in STOP_WORDS)


@dataclass(frozen=True)
class Chunk:
    source: str
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def load_chunks(directory: Path, max_chars: int = 900) -> list[Chunk]:
    if not directory.is_dir():
        raise ValueError("Каталог базы знаний не найден")
    if max_chars < 1:
        raise ValueError("max_chars должен быть положительным")
    chunks = []
    for path in sorted(directory.rglob("*.txt")):
        if path.is_symlink():
            continue
        source = path.relative_to(directory).as_posix()
        buffer, first, last = [], 0, 0

        def flush():
            if buffer:
                chunks.append(Chunk(source, first, last, "\n".join(buffer)))
                buffer.clear()

        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                flush()
                continue
            for offset in range(0, len(line), max_chars):
                part = line[offset:offset + max_chars]
                if sum(len(x) + 1 for x in buffer) + len(part) > max_chars:
                    flush()
                if not buffer:
                    first = line_number
                last = line_number
                buffer.append(part)
        flush()
    if not chunks:
        raise ValueError("В базе знаний нет непустых UTF-8 .txt файлов")
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5),
            preprocessor=normalize, sublinear_tf=True,
        )
        try:
            self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])
            self.char_matrix = self.char_vectorizer.fit_transform([c.text for c in chunks])
        except ValueError as exc:
            raise ValueError("В базе знаний нет индексируемых слов") from exc

    def search(self, question: str, top_k: int = 3, min_score: float = 0.18) -> list[Hit]:
        import math

        if not 1 <= top_k <= 10 or not math.isfinite(min_score) or not 0 <= min_score <= 1:
            raise ValueError("Некорректные параметры поиска")
        query = self.vectorizer.transform([question])
        char_query = self.char_vectorizer.transform([question])
        # Average two L2-normalized TF-IDF cosine scores: lexical precision
        # plus tolerance to Russian word endings. Keep zero for absent features.
        scores = (0.5 * linear_kernel(query, self.matrix).ravel()
                  + 0.5 * linear_kernel(char_query, self.char_matrix).ravel())
        # Stable tie order.
        ranked = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))
        return [Hit(self.chunks[i], float(score)) for i, score in ranked
                if score > 0 and score >= min_score][:top_k]
