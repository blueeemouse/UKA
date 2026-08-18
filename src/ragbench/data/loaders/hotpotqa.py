"""HotpotQA distractor loader for per-question document QA."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ...core.types import Document, Sample


def _flatten_context(row_context: object) -> list[Document]:
    """Map HotpotQA's title/sentence arrays to one paragraph per document."""
    context = row_context
    titles = list(context["title"])
    sentence_lists = list(context["sentences"])
    docs: list[Document] = []
    for title, sentences in zip(titles, sentence_lists):
        text = " ".join(str(sentence) for sentence in sentences).strip()
        if text:
            docs.append(
                Document(
                    doc_id=str(title),
                    title=str(title),
                    text=text,
                    metadata={"sentences": [str(sentence) for sentence in sentences]},
                )
            )
    return docs


def _supporting_titles(supporting_facts: object) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for title in list(supporting_facts["title"]):
        value = str(title)
        if value not in seen:
            result.append(value)
            seen.add(value)
    return result


def load_hotpotqa(parquet_path: str | Path, n_samples: int | None = None) -> list[Sample]:
    """Load HotpotQA distractor samples with their per-question mini-corpus."""
    frame = pd.read_parquet(str(parquet_path))
    if n_samples is not None:
        frame = frame.head(n_samples)

    samples = []
    for _, row in frame.iterrows():
        samples.append(
            Sample(
                qid=str(row["id"]),
                question=str(row["question"]),
                answers=[str(row["answer"])],
                supporting_doc_ids=_supporting_titles(row["supporting_facts"]),
                context_docs=_flatten_context(row["context"]),
                metadata={
                    "dataset": "hotpotqa",
                    "type": str(row.get("type", "")),
                    "level": str(row.get("level", "")),
                },
            )
        )
    return samples


def iter_hotpotqa(
    parquet_path: str | Path,
    batch_size: int = 64,
    n_samples: int | None = None,
) -> Iterable[list[Sample]]:
    """Yield the same per-row mapping as :func:`load_hotpotqa` in batches.

    This preserves the streaming-shaped public API used in the main worktree;
    it is not used by the document-QA runner itself.
    """
    samples = load_hotpotqa(parquet_path, n_samples=n_samples)
    for start in range(0, len(samples), batch_size):
        yield samples[start : start + batch_size]
