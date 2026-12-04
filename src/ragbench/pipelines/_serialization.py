"""Shared JSON and document serialization for benchmark traces."""
from dataclasses import asdict, is_dataclass
from typing import Any

from ..core.types import Document


def json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "__dict__"):
        return value.__dict__
    return str(value)


def document_to_dict(document: Document) -> dict[str, Any]:
    return {
        "doc_id": document.doc_id,
        "title": document.title,
        "score": document.score,
        "text": document.text[:1000],
        "metadata": document.metadata,
    }
