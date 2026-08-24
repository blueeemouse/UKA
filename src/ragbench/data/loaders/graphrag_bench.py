"""Loader for GraphRAG-Bench medical and novel subsets.

The loader follows the main-branch data protocol: one subset is loaded with a
shared corpus, while each question keeps its source name and evidence in
metadata.  Corpus chunking is deliberately kept here rather than in a memory
adapter so all downstream methods see the same documents.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ...core.types import Document, Sample


DEFAULT_ROOT = Path("/raid5/zhiyangli/benchmark/GraphRAG-Bench")


def _read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n+", text)
    if len(parts) <= 1:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [re.sub(r"\s+", " ", part).strip() for part in parts if part.strip()]


def _chunk_text(
    text: str,
    *,
    doc_prefix: str,
    title: str,
    max_chars: int,
    overlap_chars: int,
) -> list[Document]:
    units = _paragraphs(text)
    chunks: list[Document] = []
    buffer: list[str] = []
    buffer_len = 0

    def flush() -> None:
        nonlocal buffer, buffer_len
        if not buffer:
            return
        chunk_text = "\n".join(buffer).strip()
        if chunk_text:
            chunks.append(
                Document(
                    doc_id=f"{doc_prefix}::chunk{len(chunks):05d}",
                    title=title,
                    text=chunk_text,
                    metadata={
                        "source_doc_id": doc_prefix,
                        "chunk_index": len(chunks),
                        "corpus_name": title,
                    },
                )
            )
        if overlap_chars <= 0:
            buffer = []
            buffer_len = 0
            return
        tail = chunk_text[-overlap_chars:].strip()
        buffer = [tail] if tail else []
        buffer_len = len(tail)

    for unit in units:
        if len(unit) > max_chars:
            flush()
            start = 0
            while start < len(unit):
                end = min(start + max_chars, len(unit))
                piece = unit[start:end].strip()
                if piece:
                    chunks.append(
                        Document(
                            doc_id=f"{doc_prefix}::chunk{len(chunks):05d}",
                            title=title,
                            text=piece,
                            metadata={
                                "source_doc_id": doc_prefix,
                                "chunk_index": len(chunks),
                                "corpus_name": title,
                            },
                        )
                    )
                if end >= len(unit):
                    break
                start = max(end - overlap_chars, start + 1)
            continue

        projected = buffer_len + len(unit) + (1 if buffer else 0)
        if projected > max_chars:
            flush()
        buffer.append(unit)
        buffer_len += len(unit) + (1 if buffer_len else 0)

    flush()
    return chunks


def load_graphrag_bench_corpus(
    root: str | Path = DEFAULT_ROOT,
    *,
    subset: str,
    max_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[Document]:
    """Load and chunk the shared corpus for one GraphRAG-Bench subset."""
    subset = subset.lower()
    if subset not in {"medical", "novel"}:
        raise ValueError(f"Unknown GraphRAG-Bench subset: {subset}")

    corpus_path = Path(root) / "Datasets" / "Corpus" / f"{subset}.json"
    corpus = _read_json(corpus_path)
    documents: list[Document] = []
    for index, item in enumerate(corpus):
        corpus_name = str(item.get("corpus_name") or subset.title())
        documents.extend(
            _chunk_text(
                str(item.get("context") or ""),
                doc_prefix=f"{subset}:{index:03d}",
                title=corpus_name,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )
    return documents


def load_graphrag_bench(
    root: str | Path = DEFAULT_ROOT,
    *,
    subset: str,
    n_samples: int | None = None,
    max_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[Sample]:
    """Load questions with the shared subset corpus attached to each sample.

    ``qid`` intentionally remains the raw benchmark id to match main.  A
    global-corpus runner should assign a unique ``Sample.sample_id`` by row
    when it emits predictions, because the Novel data contains one duplicate
    raw id.
    """
    subset = subset.lower()
    corpus_docs = load_graphrag_bench_corpus(
        root,
        subset=subset,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    question_path = Path(root) / "Datasets" / "Questions" / f"{subset}_questions.json"
    questions = _read_json(question_path)
    if n_samples is not None:
        questions = questions[:n_samples]

    samples: list[Sample] = []
    for row in questions:
        qid = str(row["id"])
        answer = str(row.get("answer") or "")
        evidence = row.get("evidence") or []
        if isinstance(evidence, str):
            evidence = [evidence]
        samples.append(
            Sample(
                qid=qid,
                question=str(row["question"]),
                answers=[answer],
                supporting_doc_ids=[],
                context_docs=corpus_docs,
                metadata={
                    "dataset": "graphrag-bench",
                    "subset": subset,
                    "source": row.get("source"),
                    "type": row.get("question_type"),
                    "level": row.get("question_type"),
                    "evidence": evidence,
                    "evidence_relations": row.get("evidence_relations"),
                    "corpus_chunks": len(corpus_docs),
                },
            )
        )
    return samples
