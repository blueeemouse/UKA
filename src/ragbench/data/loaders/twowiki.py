"""2WikiMultihopQA loader for per-question document QA."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ...core.types import Document, Sample


def _as_json(value: object) -> object:
    return json.loads(value) if isinstance(value, str) else value


def load_twowiki(parquet_path: str | Path, n_samples: int | None = None) -> list[Sample]:
    """Load 2Wiki's fixed ten-document local corpus for each question."""
    frame = pd.read_parquet(str(parquet_path))
    if n_samples is not None:
        frame = frame.head(n_samples)

    samples = []
    for _, row in frame.iterrows():
        qid = str(row["_id"])
        context = _as_json(row["context"])
        supporting_facts = _as_json(row["supporting_facts"])
        docs = []
        for index, item in enumerate(context):
            title, sentences = item
            title_text = str(title)
            text = " ".join(str(sentence) for sentence in sentences).strip()
            if text:
                docs.append(
                    Document(
                        doc_id=f"{qid}::{index}",
                        title=title_text,
                        text=text,
                        metadata={"source_rank": index, "source_title": title_text},
                    )
                )
        supporting_titles = []
        seen = set()
        for fact in supporting_facts:
            title = str(fact[0])
            if title not in seen:
                supporting_titles.append(title)
                seen.add(title)
        samples.append(
            Sample(
                qid=qid,
                question=str(row["question"]),
                answers=[str(row["answer"])],
                supporting_doc_ids=supporting_titles,
                context_docs=docs,
                metadata={"dataset": "2wikimultihopqa", "type": str(row.get("type", ""))},
            )
        )
    return samples
