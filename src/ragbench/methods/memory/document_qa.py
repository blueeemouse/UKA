"""Shared document-QA conventions for memory-method variants.

These helpers deliberately preserve the source documents as documents.  They
must not be used by the conversation-oriented adapters: document QA has no
speaker, user preference, or event-time semantics to fabricate.
"""

from __future__ import annotations

from ...core.types import Document, Sample


DOCUMENT_QA_SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. Use ONLY the provided "
    "context to answer. If the answer is a named entity, date, number, or short "
    "phrase, reply with that span only (no extra words, no full sentences). "
    "If the context is insufficient, answer with your best guess based on the context."
)


DOCUMENT_QA_ANSWER_PROMPT = """Context:
{context}

Question: {question}
Answer:"""


# This is deliberately phrased as an input-specific refinement, not as a
# contradiction of a conversation-memory method's system prompt.  Methods may
# use it only through an upstream-supported custom-instruction hook.
DOCUMENT_QA_FACT_EXTRACTION_INSTRUCTIONS = """For this memory-creation call, treat the new-message content as a reference source for downstream factual question answering.

Extract atomic, self-contained factual memories explicitly supported by the source. Preserve named entities, dates, quantities, relations, and qualifiers. Retain source-specific facts that may answer factual questions.

Write facts directly rather than attributing them to a user, speaker, or conversation. Do not infer preferences, intentions, or facts not stated in the source."""


DOCUMENT_QA_GRAPH_RELATION_INSTRUCTIONS = (
    "Extract only entity relationships explicitly supported by the reference source. "
    "Treat the source as factual evidence for downstream question answering, not as "
    "a personal conversation or user profile. Do not infer unstated relationships, "
    "preferences, intentions, or events. This input is not a user message: never "
    "introduce USER_ID as an entity, source, or destination."
)


def format_document_qa_context(documents: list[Document]) -> str:
    """Use main's QA context layout while retaining memory provenance."""
    parts: list[str] = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata if isinstance(document.metadata, dict) else {}
        # A few adapters retain the original rendered ``Title / Source``
        # payload as their memory text for provenance.  Do not add a second
        # title wrapper when that exact payload is retrieved for answering.
        if metadata.get("document_qa_rendered"):
            parts.append(f"[{index}]\n{document.text}")
            continue
        source_ids = metadata.get("source_ids")
        source_title = metadata.get("title") or metadata.get("source_id")
        if not source_title and isinstance(source_ids, list) and source_ids:
            source_title = ", ".join(str(source_id) for source_id in source_ids)
        title = str(source_title or document.title or document.doc_id)
        parts.append(f"[{index}] Title: {title}\n{document.text}")
    return "\n\n".join(parts)


def render_document(document: Document) -> str:
    """Render a source document without inventing dialogue metadata."""
    title = (document.title or "").strip()
    source = str(document.doc_id)
    header = f"Source: {source}"
    if title:
        header = f"Title: {title}\n{header}"
    return f"{header}\n\n{document.text.strip()}"


def truncate_rendered_document(
    document: Document,
    *,
    tokenizer: object | None,
    token_budget: int | None,
) -> tuple[Document, dict[str, object] | None]:
    """Return a document safe for one memory-ingestion call.

    ``token_budget`` deliberately applies only to the rendered source document,
    not to an upstream method's private extraction prompt.  Callers choose a
    conservative value that leaves room for that prompt and for generation.
    """
    if token_budget is None:
        return document, None
    if token_budget <= 0:
        raise ValueError("ingest_document_token_budget must be positive when enabled.")
    if tokenizer is None:
        raise RuntimeError("An ingest tokenizer is required when token budgeting is enabled.")

    rendered = render_document(document)
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)  # type: ignore[attr-defined]
    original_tokens = len(token_ids)
    if original_tokens <= token_budget:
        return document, None

    truncated_text = tokenizer.decode(  # type: ignore[attr-defined]
        token_ids[:token_budget],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
    limited = Document(
        doc_id=document.doc_id,
        title=document.title,
        # ``render_document`` must not add the title/source twice after a
        # token-level cut, so retain the already rendered representation.
        text=truncated_text,
        metadata={**document.metadata, "document_qa_rendered": True},
    )
    return limited, {
        "source_id": document.doc_id,
        "original_rendered_document_tokens": original_tokens,
        "sent_rendered_document_tokens": token_budget,
        "token_count_scope": "rendered_document_without_upstream_prompt",
    }


def render_ingest_document(document: Document) -> str:
    """Render a normal source document or an already token-truncated payload."""
    if document.metadata.get("document_qa_rendered"):
        return document.text
    return render_document(document)


def document_turns(sample: Sample) -> list[dict[str, object]]:
    """Adapt source documents to A-MEM's note API, retaining provenance."""
    return [
        {
            "turn_id": document.doc_id,
            "content": document.text,
            "role": "document",
            "timestamp": None,
            "metadata": {
                **document.metadata,
                "source_ids": [document.doc_id],
                "title": document.title or "",
                "source_rank": index,
                "input_mode": "document_qa",
            },
        }
        for index, document in enumerate(sample.context_docs)
        if document.text.strip()
    ]
