"""FRAMES loader matching the main worktree's local-evidence protocol."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

from ...core.types import Document, Sample


DEFAULT_ROOT = Path("/raid5/zhiyangli/benchmark/frames-benchmark")
DEFAULT_ARTICLE_CACHE = DEFAULT_ROOT / "wiki_articles.jsonl"


def _wiki_title(url: str) -> str:
    parsed = urlparse(url)
    title = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return unquote(title).replace("_", " ")


def _wiki_cache_key(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    title = path.rsplit("/", 1)[-1]
    return unquote(title).split("#", 1)[0].replace("_", " ")


def _parse_wiki_links(row: dict[str, str]) -> list[str]:
    raw_links = (row.get("wiki_links") or "").strip()
    if raw_links:
        try:
            parsed = ast.literal_eval(raw_links)
            if isinstance(parsed, list):
                return [str(link) for link in parsed if str(link).strip()]
        except (SyntaxError, ValueError):
            pass

    return [
        value.strip()
        for key, value in row.items()
        if key.startswith("wikipedia_link") and value.strip()
    ]


def _load_article_cache(path: str | Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    cache_path = Path(path)
    if not cache_path.exists():
        return {}

    articles: dict[str, dict[str, str]] = {}
    with cache_path.open("r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if not line.strip():
                continue
            record = json.loads(line)
            title = str(record.get("title") or "").strip()
            text = str(record.get("text") or record.get("extract") or "").strip()
            if not title or not text:
                continue
            articles[title] = {
                "title": title,
                "text": text,
                "url": str(record.get("url") or ""),
                "pageid": str(record.get("pageid") or ""),
            }
            original_title = str(record.get("original_title") or "").strip()
            if original_title and original_title not in articles:
                articles[original_title] = articles[title]
    return articles


def load_frames(
    root: str | Path = DEFAULT_ROOT,
    *,
    split: str = "test",
    n_samples: int | None = None,
    article_cache: str | Path | None = DEFAULT_ARTICLE_CACHE,
    skip_missing_articles: bool = False,
) -> list[Sample]:
    """Load FRAMES rows with one question-local set of linked documents.

    This follows the main worktree's protocol. URL resolution is local-cache
    based; this loader does not make network requests. When article text is
    absent, a title/URL placeholder is retained unless
    ``skip_missing_articles`` is enabled.
    """

    path = Path(root) / f"{split}.tsv"
    articles = _load_article_cache(article_cache)
    samples: list[Sample] = []
    with path.open("r", encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        for row in reader:
            qid = str(row.get("") or len(samples))
            question = (row.get("Prompt") or "").strip()
            answer = (row.get("Answer") or "").strip()
            reasoning_types = (row.get("reasoning_types") or "").strip()
            links = _parse_wiki_links(row)

            documents: list[Document] = []
            for index, link in enumerate(links):
                title = _wiki_title(link)
                cache_key = _wiki_cache_key(link)
                article = articles.get(cache_key) or articles.get(title)
                if article:
                    doc_title = article["title"]
                    text = article["text"]
                    metadata = {
                        "url": article.get("url") or link,
                        "source_url": link,
                        "pageid": article.get("pageid") or "",
                        "has_article_text": True,
                    }
                else:
                    doc_title = title
                    text = f"Wikipedia title: {title}\nURL: {link}"
                    metadata = {"url": link, "has_article_text": False}

                documents.append(
                    Document(
                        doc_id=f"{qid}:wiki:{index}",
                        title=doc_title,
                        text=text,
                        metadata=metadata,
                    )
                )

            missing_count = sum(
                1 for document in documents if not document.metadata.get("has_article_text")
            )
            if skip_missing_articles and missing_count:
                continue

            samples.append(
                Sample(
                    qid=qid,
                    question=question,
                    answers=[answer],
                    supporting_doc_ids=[document.doc_id for document in documents],
                    context_docs=documents,
                    metadata={
                        "dataset": "frames",
                        "split": split,
                        "type": reasoning_types,
                        "level": reasoning_types,
                        "wiki_links": links,
                        "article_cache": str(article_cache) if article_cache else "",
                        "article_docs": len(documents) - missing_count,
                        "missing_article_docs": missing_count,
                    },
                )
            )
            if n_samples is not None and len(samples) >= n_samples:
                break

    return samples
