"""TriviaQA search-result loader for per-question document QA."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ...core.types import Document, Sample


def _answers(answer: object) -> list[str]:
    """Mirror the main-worktree TriviaQA gold-answer selection exactly."""
    payload = answer if isinstance(answer, dict) else {}
    aliases = payload.get("aliases", [])
    values = [str(item) for item in aliases if item and str(item).strip()] if isinstance(aliases, list) else []
    if not values:
        value = str(payload.get("value") or "").strip()
        if value and value != "<unk>":
            values = [value]
    return values or [""]


def load_triviaqa(
    parquet_path: str | Path,
    n_samples: int | None = None,
    max_search_results: int = 10,
) -> list[Sample]:
    """Load one local search-result corpus per TriviaQA question."""
    frame = pd.read_parquet(str(parquet_path))
    if n_samples is not None:
        frame = frame.head(n_samples)

    samples = []
    for _, row in frame.iterrows():
        qid = str(row.get("question_id", ""))
        results = row["search_results"]
        descriptions = list(results.get("description", []))
        titles = list(results.get("title", []))
        docs = []
        for index, description in enumerate(descriptions[:max_search_results]):
            text = str(description or "").strip()
            if not text:
                continue
            title = str(titles[index]).strip() if index < len(titles) and titles[index] else f"Search Result {index + 1}"
            docs.append(
                Document(
                    doc_id=f"{qid}_search_{index}",
                    title=title,
                    text=text,
                )
            )
        samples.append(
            Sample(
                qid=qid,
                question=str(row["question"]),
                answers=_answers(row["answer"]),
                context_docs=docs,
                metadata={"dataset": "triviaqa", "question_source": str(row.get("question_source", ""))},
            )
        )
    return samples


def iter_triviaqa(
    parquet_path: str | Path,
    batch_size: int = 64,
    n_samples: int | None = None,
    max_search_results: int = 10,
) -> Iterable[list[Sample]]:
    """Yield the same per-row mapping as :func:`load_triviaqa` in batches."""
    samples = load_triviaqa(
        parquet_path,
        n_samples=n_samples,
        max_search_results=max_search_results,
    )
    for start in range(0, len(samples), batch_size):
        yield samples[start : start + batch_size]
