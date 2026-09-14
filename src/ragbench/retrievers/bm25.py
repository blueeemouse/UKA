"""Local title-and-text BM25 retriever used by the IRCoT source alignment."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import replace

from ..core.types import Document

ENGLISH_STOP = frozenset(
    [
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
        "into", "is", "it", "no", "not", "of", "on", "or", "such", "that", "the",
        "their", "then", "there", "these", "they", "this", "to", "was", "will", "with",
    ]
)


class BM25Retriever:
    """In-memory BM25 over separate title and paragraph fields.

    This follows the local backend shipped with the main-branch IRCoT port:
    both fields contribute BM25 scores, with English stop-word removal and
    Porter stemming. It is intentionally local and does not require an
    external Elasticsearch service.
    """

    name = "bm25-local-english-two-field"

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        from nltk.stem import PorterStemmer

        self.stemmer = PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM)
        self.k1 = k1
        self.b = b
        self._signature: tuple[tuple[str, str | None, str], ...] | None = None
        self._corpus: list[Document] = []
        self.fields: list[tuple[list[int], float, dict[str, list[tuple[int, int]]]]] = []

    def tokenize(self, text: str) -> list[str]:
        text = re.sub(r"['’]s\b", "", text.lower())
        return [
            self.stemmer.stem(word)
            for word in re.findall(r"\w+", text)
            if word not in ENGLISH_STOP
        ]

    def index_documents(self, docs: list[Document]) -> None:
        signature = tuple((d.doc_id, d.title, d.text) for d in docs)
        if signature == self._signature:
            return
        if len({d.doc_id for d in docs}) != len(docs):
            raise ValueError("Duplicate corpus doc_ids")

        self._signature = signature
        self._corpus = list(docs)
        self.fields = []
        for field in ("title", "text"):
            counts = [Counter(self.tokenize(getattr(doc, field) or "")) for doc in docs]
            lengths = [sum(counter.values()) for counter in counts]
            postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
            for index, counter in enumerate(counts):
                for term, term_frequency in counter.items():
                    postings[term].append((index, term_frequency))
            self.fields.append((lengths, sum(lengths) / max(1, len(docs)), postings))

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not self._corpus:
            return []

        scores: defaultdict[int, float] = defaultdict(float)
        terms = set(self.tokenize(query))
        for lengths, average_length, postings in self.fields:
            document_count = sum(length > 0 for length in lengths)
            for term in terms:
                hits = postings.get(term, [])
                if not hits:
                    continue
                idf = math.log(1 + (document_count - len(hits) + 0.5) / (len(hits) + 0.5))
                for index, term_frequency in hits:
                    norm = self.k1 * (
                        1 - self.b + self.b * lengths[index] / max(average_length, 1e-12)
                    )
                    scores[index] += idf * term_frequency / (term_frequency + norm)

        order = sorted(scores, key=lambda index: (-scores[index], index))[:100]
        unique: dict[str, int] = {}
        for index in order:
            unique[self._corpus[index].text.strip().lower()] = index
        order = sorted(unique.values(), key=lambda index: (-scores[index], index))[:top_k]
        return [replace(self._corpus[index], score=scores[index]) for index in order]
