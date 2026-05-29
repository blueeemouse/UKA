from __future__ import annotations

from abc import ABC, abstractmethod

from .types import Answer, Query, Sample, Trace


class RAGMethod(ABC):
    name: str = "base"
    requires_corpus_index: bool = True
    requires_training: bool = False
    supports_streaming: bool = False

    def build_index(self, corpus_path: str, index_dir: str) -> None:
        """Build a one-time index. Default no-op for methods that index per-sample."""
        return None

    def load_index(self, index_dir: str) -> None:
        """Load a prebuilt index. Default no-op for methods that index per-sample."""
        return None

    def prepare_sample(self, sample: Sample) -> None:
        """Hook called before `answer` to let methods build a per-sample index
        (e.g. for HotpotQA distractor where each question carries its own paragraphs).

        Default no-op.
        """
        return None

    @abstractmethod
    def answer(self, query: Query) -> tuple[Answer, Trace]:
        """Answer a single query. Trace must include retrieved_docs and timing."""

    def batch_answer(self, queries: list[Query]) -> list[tuple[Answer, Trace]]:
        return [self.answer(q) for q in queries]
