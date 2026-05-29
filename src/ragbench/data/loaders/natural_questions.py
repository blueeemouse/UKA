"""Natural Questions loader.

Reads the Natural Questions dataset JSONL format and converts each row to a
unified :class:`Sample`.

Natural Questions provides:
- question_text: The question
- document_html: The HTML document containing the answer
- annotations: Multiple annotations with long/short answers

We extract:
- question as the query
- short answers as ground truth (from the first annotation)
- long answer as context document (cleaned HTML)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import re

import json
from bs4 import BeautifulSoup

from ragbench.core.types import Document, Sample


def _extract_tokens(tokens: list[dict], start_idx: int, end_idx: int) -> str:
    """Extract text from token list using index ranges."""
    selected_tokens = []
    for token in tokens:
        if token.get("html_token", False):
            continue
        if start_idx <= token.get("start_byte", 0) < end_idx:
            selected_tokens.append(token.get("token", ""))
    return " ".join(selected_tokens)


def _extract_answer_text(data: dict) -> list[str]:
    """Extract answers from the first annotation.

    Uses token-based extraction for cleaner results.
    """
    if not data.get("annotations"):
        return [""]

    annotation = data["annotations"][0]
    html = data["document_html"]
    tokens = data.get("document_tokens", [])

    # Try short answers first using tokens
    short_answers = annotation.get("short_answers", [])
    if short_answers and tokens:
        answers = []
        for short in short_answers:
            start = short.get("start_byte", 0)
            end = short.get("end_byte", len(html))
            text = _extract_tokens(tokens, start, end)
            if text:
                answers.append(text)
        if answers:
            return answers

    # Fall back to long answer candidate using tokens
    long_answer = annotation.get("long_answer", {})
    idx = long_answer.get("candidate_index", -1)
    candidates = data.get("long_answer_candidates", [])

    if idx >= 0 and idx < len(candidates) and tokens:
        candidate = candidates[idx]
        start = candidate.get("start_byte", 0)
        end = candidate.get("end_byte", len(html))
        text = _extract_tokens(tokens, start, end)
        if text:
            # Take first sentence as answer
            sentences = text.split('. ')
            if sentences:
                answer = sentences[0]
                if not answer.endswith('.'):
                    answer += '.'
                return [answer]

    return [""]


def _extract_long_answer_text(data: dict) -> str:
    """Extract the long answer as context text using tokens."""
    if not data.get("annotations"):
        return ""

    annotation = data["annotations"][0]
    long_answer = annotation.get("long_answer", {})

    if not long_answer or long_answer.get("candidate_index", -1) < 0:
        return ""

    html = data["document_html"]
    tokens = data.get("document_tokens", [])
    idx = long_answer.get("candidate_index", -1)
    candidates = data.get("long_answer_candidates", [])

    if idx >= 0 and idx < len(candidates):
        candidate = candidates[idx]
        start = candidate.get("start_byte", 0)
        end = candidate.get("end_byte", len(html))

        # Use token extraction for clean text
        if tokens:
            return _extract_tokens(tokens, start, end)

        # Fallback to HTML
        text = html[start:end]
        soup = BeautifulSoup(text, "html.parser")
        return soup.get_text(separator=" ", strip=True)

    return ""


def _split_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs."""
    paragraphs = []
    current = []

    for line in text.split("\n"):
        line = line.strip()
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []

    if current:
        paragraphs.append(" ".join(current))

    return [p for p in paragraphs if p]


def load_natural_questions(
    jsonl_path: str | Path,
    n_samples: int | None = None,
    skip_empty: bool = True,
) -> list[Sample]:
    """Load Natural Questions samples from a JSONL file.

    Args:
        jsonl_path: Path to the NQ JSONL file.
        n_samples: optional cap (useful for smoke tests).
        skip_empty: skip samples with empty answers.
    """
    samples: list[Sample] = []
    processed = 0
    total = 0

    with open(jsonl_path) as f:
        for line in f:
            if n_samples is not None and processed >= n_samples:
                break

            data = json.loads(line)
            total += 1

            # Extract question and answers
            question = data.get("question_text", "")
            answers = _extract_answer_text(data)

            # Skip samples with empty answers if requested
            if skip_empty and not any(answers):
                continue

            processed += 1

            # Use long answer as context
            long_answer_text = _extract_long_answer_text(data)

            # Create context documents from paragraphs
            context_docs = []
            if long_answer_text:
                paragraphs = _split_paragraphs(long_answer_text)
                for j, para in enumerate(paragraphs):
                    context_docs.append(
                        Document(
                            doc_id=f"{data.get('example_id', total)}_p{j}",
                            text=para,
                            title=data.get("document_title", ""),
                        )
                    )

            samples.append(
                Sample(
                    qid=str(data.get("example_id", total)),
                    question=question,
                    answers=answers,
                    context_docs=context_docs,
                    metadata={
                        "document_url": data.get("document_url", ""),
                        "document_title": data.get("document_title", ""),
                    },
                )
            )

    print(f"Loaded {len(samples)} valid samples from {total} total")
    return samples


def iter_natural_questions(
    jsonl_path: str | Path,
    batch_size: int = 64,
    n_samples: int | None = None,
    skip_empty: bool = True,
) -> Iterable[list[Sample]]:
    """Stream samples in batches (for memory-bounded runs)."""
    batch: list[Sample] = []
    processed = 0
    total = 0

    with open(jsonl_path) as f:
        for line in f:
            if n_samples is not None and processed >= n_samples:
                break

            data = json.loads(line)
            total += 1

            question = data.get("question_text", "")
            answers = _extract_answer_text(data)

            # Skip samples with empty answers if requested
            if skip_empty and not any(answers):
                continue

            processed += 1
            long_answer_text = _extract_long_answer_text(data)

            context_docs = []
            if long_answer_text:
                paragraphs = _split_paragraphs(long_answer_text)
                for j, para in enumerate(paragraphs):
                    context_docs.append(
                        Document(
                            doc_id=f"{data.get('example_id', total)}_p{j}",
                            text=para,
                            title=data.get("document_title", ""),
                        )
                    )

            batch.append(
                Sample(
                    qid=str(data.get("example_id", total)),
                    question=question,
                    answers=answers,
                    context_docs=context_docs,
                    metadata={
                        "document_url": data.get("document_url", ""),
                        "document_title": data.get("document_title", ""),
                    },
                )
            )

            if len(batch) >= batch_size:
                yield batch
                batch = []

    if batch:
        yield batch