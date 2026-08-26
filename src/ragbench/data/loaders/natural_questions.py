"""Natural Questions HTML loader for per-question document QA.

This is intentionally the ``nq-html`` variant only.  Each JSONL row contains
one question and a local HTML snapshot of its associated Wikipedia page.  The
loader cleans that HTML and exposes paragraph-level ``Document`` objects,
matching the current main-worktree NQ runner.

The historical long-answer-only and shared-KB variants are deliberately not
handled here; they have different corpus semantics and should not be confused
with ``nq-html``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from ...core.types import Document, Sample


def _extract_tokens(tokens: list[dict], start_idx: int, end_idx: int) -> str:
    """Extract non-HTML tokens whose byte ranges fall in ``[start_idx,end_idx)``."""
    selected_tokens = []
    for token in tokens:
        if token.get("html_token", False):
            continue
        if start_idx <= token.get("start_byte", 0) < end_idx:
            selected_tokens.append(token.get("token", ""))
    return " ".join(selected_tokens)


def _extract_answer_text(data: dict) -> list[str]:
    """Extract the first annotation's short answer, with long-answer fallback."""
    if not data.get("annotations"):
        return [""]

    annotation = data["annotations"][0]
    html = data.get("document_html", "")
    tokens = data.get("document_tokens", [])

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

    long_answer = annotation.get("long_answer", {})
    candidate_index = long_answer.get("candidate_index", -1)
    candidates = data.get("long_answer_candidates", [])
    if 0 <= candidate_index < len(candidates) and tokens:
        candidate = candidates[candidate_index]
        start = candidate.get("start_byte", 0)
        end = candidate.get("end_byte", len(html))
        text = _extract_tokens(tokens, start, end)
        if text:
            first_sentence = text.split(". ")[0]
            if first_sentence:
                return [first_sentence if first_sentence.endswith(".") else f"{first_sentence}."]

    return [""]


def _extract_all_paragraphs_from_html(html: str) -> list[str]:
    """Clean one NQ HTML snapshot and return unique paragraph-level text.

    BeautifulSoup is imported lazily so importing the framework does not make
    every environment install an NQ-only parser.  The main-worktree lock
    currently records BeautifulSoup 4.15.0; the exact parser version should
    be pinned in the dedicated NQ environment for a reproducible rerun.
    """
    try:
        from bs4 import BeautifulSoup
    except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
        raise ModuleNotFoundError(
            "NQ-HTML loading requires beautifulsoup4; install it before "
            "running this benchmark."
        ) from exc

    soup = BeautifulSoup(html, "html.parser")
    for script in soup(["script", "style", "nav", "footer", "header", "aside"]):
        script.decompose()

    paragraphs = []
    for tag in soup.find_all(
        ["p", "div", "article", "section", "li", "h1", "h2", "h3", "h4", "h5", "h6"]
    ):
        text = tag.get_text(separator=" ", strip=True)
        if text and len(text) > 20:
            paragraphs.append(text)

    seen: set[str] = set()
    unique_paragraphs = []
    for paragraph in paragraphs:
        if paragraph not in seen:
            seen.add(paragraph)
            unique_paragraphs.append(paragraph)
    return unique_paragraphs


def _build_sample(data: dict, fallback_qid: int, *, skip_empty: bool) -> Sample | None:
    """Convert one raw JSONL row to a sample, or skip an empty-answer row."""
    question = data.get("question_text", "")
    answers = _extract_answer_text(data)
    if skip_empty and not any(answers):
        return None

    paragraphs = _extract_all_paragraphs_from_html(data.get("document_html", ""))
    qid = str(data.get("example_id", fallback_qid))
    context_docs = [
        Document(
            doc_id=f"{qid}_p{index}",
            text=paragraph,
            title=data.get("document_title", ""),
        )
        for index, paragraph in enumerate(paragraphs)
    ]
    return Sample(
        qid=qid,
        question=question,
        answers=answers,
        context_docs=context_docs,
        metadata={
            "dataset": "nq_html",
            "document_url": data.get("document_url", ""),
            "document_title": data.get("document_title", ""),
            "input_mode": "document_qa",
            "corpus_scope": "sample",
        },
    )


def load_natural_questions(
    jsonl_path: str | Path,
    n_samples: int | None = None,
    skip_empty: bool = True,
) -> list[Sample]:
    """Load the current main-worktree NQ-HTML protocol.

    ``n_samples`` counts valid, non-empty-answer samples, matching main's
    loader.  Each sample retains only its own cleaned HTML paragraphs.
    """
    samples: list[Sample] = []
    processed = 0
    total = 0

    with Path(jsonl_path).open(encoding="utf-8") as file_obj:
        for line in file_obj:
            if n_samples is not None and processed >= n_samples:
                break
            total += 1
            sample = _build_sample(json.loads(line), total, skip_empty=skip_empty)
            if sample is None:
                continue
            samples.append(sample)
            processed += 1

    print(f"Loaded {len(samples)} valid NQ-HTML samples from {total} total")
    return samples


def iter_natural_questions(
    jsonl_path: str | Path,
    batch_size: int = 64,
    n_samples: int | None = None,
    skip_empty: bool = True,
) -> Iterable[list[Sample]]:
    """Yield NQ-HTML samples in bounded batches as main's public API."""
    batch: list[Sample] = []
    processed = 0
    total = 0
    with Path(jsonl_path).open(encoding="utf-8") as file_obj:
        for line in file_obj:
            if n_samples is not None and processed >= n_samples:
                break
            total += 1
            sample = _build_sample(json.loads(line), total, skip_empty=skip_empty)
            if sample is None:
                continue
            batch.append(sample)
            processed += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch
