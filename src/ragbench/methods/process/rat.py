"""RAT: Retrieval-Augmented Thoughts for sample-local memory evidence."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever


DRAFT_SYSTEM = (
    "You are a careful question-answering assistant. Draft a concise, structured "
    "answer plan for the question. Use separate short paragraphs for distinct "
    "facts or reasoning steps. Do not include unsupported details."
)
DRAFT_TEMPLATE = """Question: {question}

Draft a concise answer plan in {num_steps} short paragraphs."""
QUERY_SYSTEM = (
    "You are a retrieval query generator. Given the original question and the "
    "current draft, write one short factual search query that would retrieve "
    "evidence needed to verify or improve the latest part of the draft. Return only the query."
)
QUERY_TEMPLATE = """Question: {question}

Current draft:
{draft}

Retrieval query:"""
REVISE_SYSTEM = (
    "You revise draft answers using only the provided evidence. Correct errors, "
    "add missing evidence-backed details, and remove unsupported claims. Keep the "
    "draft concise and focused on answering the question."
)
REVISE_TEMPLATE = """Evidence:
{context}

Question: {question}

Current draft:
{draft}

Revised draft:"""
FINAL_SYSTEM = (
    "You are a precise question-answering assistant. Use ONLY the provided conversation history "
    "context and revised draft to answer. If the answer is a named entity, date, number, or short "
    "phrase, reply with that span only. If the provided history does not contain enough information, "
    "answer as specifically as possible from the available history and do not introduce unrelated facts."
)
FINAL_TEMPLATE = """Conversation history context:
{context}

Revised draft:
{draft}

Question: {question}
Answer:"""


def _split_draft(text: str, max_steps: int) -> list[str]:
    """Split draft output into thought units without model-specific markup."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in re.split(r"\n\s*\n", cleaned) if part.strip()]
    if len(parts) <= 1:
        parts = [
            re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
            for line in cleaned.splitlines()
            if line.strip()
        ]
    if len(parts) <= 1:
        parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]
    return parts[:max_steps] or [cleaned]


@dataclass
class RATConfig:
    method_name: str = "rat"
    top_k: int = 10
    chunk_mode: str = "paragraph"
    max_steps: int = 4
    draft_tokens: int = 384
    query_tokens: int = 64
    revise_tokens: int = 512
    answer_max_tokens: int = 128
    temperature: float = 0.0
    draft_temperature: float = 0.2


class RAT(RAGMethod):
    """Retrieval-Augmented Thoughts adapted to local memory evidence."""

    name = "rat"
    requires_corpus_index = False

    def __init__(self, retriever: DenseRetriever, llm: LLMClient, config: RATConfig | None = None):
        self.retriever = retriever
        self.llm = llm
        self.config = config or RATConfig()

    def _chunk(self, docs: list[Document]) -> list[Document]:
        if self.config.chunk_mode == "paragraph":
            return list(docs)
        if self.config.chunk_mode == "sentence":
            chunks: list[Document] = []
            for doc in docs:
                sentences = doc.metadata.get("sentences") or [doc.text]
                for index, sentence in enumerate(sentences):
                    sentence = str(sentence or "").strip()
                    if sentence:
                        chunks.append(
                            Document(
                                doc_id=f"{doc.doc_id}::{index}",
                                text=sentence,
                                title=doc.title,
                                metadata={"parent_doc_id": doc.doc_id, "sent_id": index},
                            )
                        )
            return chunks
        raise ValueError(f"Unknown chunk_mode: {self.config.chunk_mode}")

    def prepare_sample(self, sample: Sample) -> None:
        self.retriever.index_documents(self._chunk(sample.context_docs))

    @staticmethod
    def _format_context(docs: list[Document]) -> str:
        return "\n\n".join(
            f"[{index}] Title: {doc.title or doc.doc_id}\n{doc.text}"
            for index, doc in enumerate(docs, start=1)
        )

    @staticmethod
    def _add_usage(usage: dict[str, int], response: object) -> None:
        usage["prompt_tokens"] += int(getattr(response, "prompt_tokens", 0) or 0)
        usage["completion_tokens"] += int(getattr(response, "completion_tokens", 0) or 0)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        started = time.perf_counter()
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        reasoning_steps: list[str] = []
        tool_calls: list[dict[str, object]] = []
        retrieved_by_id: dict[str, Document] = {}

        draft_response = self.llm.complete(
            DRAFT_TEMPLATE.format(question=query.question, num_steps=self.config.max_steps),
            system=DRAFT_SYSTEM,
            max_tokens=self.config.draft_tokens,
            temperature=self.config.draft_temperature,
        )
        self._add_usage(usage, draft_response)
        draft_parts = _split_draft(draft_response.text, self.config.max_steps)
        answer_draft = ""
        generated_queries: list[str] = []
        revisions: list[str] = []

        for step, part in enumerate(draft_parts, start=1):
            answer_draft = f"{answer_draft}\n\n{part}".strip()
            query_response = self.llm.complete(
                QUERY_TEMPLATE.format(question=query.question, draft=answer_draft),
                system=QUERY_SYSTEM,
                max_tokens=self.config.query_tokens,
                temperature=self.config.temperature,
            )
            self._add_usage(usage, query_response)
            query_text = query_response.text.strip()
            retrieval_query = query_text.splitlines()[0].strip('" ') if query_text else query.question
            retrieval_query = retrieval_query or query.question
            generated_queries.append(retrieval_query)

            docs = self.retriever.search(retrieval_query, top_k=self.config.top_k)
            for doc in docs:
                retrieved_by_id[doc.doc_id] = doc
            revise_response = self.llm.complete(
                REVISE_TEMPLATE.format(
                    context=self._format_context(docs),
                    question=query.question,
                    draft=answer_draft,
                ),
                system=REVISE_SYSTEM,
                max_tokens=self.config.revise_tokens,
                temperature=self.config.temperature,
            )
            self._add_usage(usage, revise_response)
            answer_draft = revise_response.text.strip() or answer_draft
            revisions.append(revise_response.text)
            reasoning_steps.append(
                f"Step {step}: generated query {retrieval_query!r}, retrieved {len(docs)} docs, revised draft."
            )
            tool_calls.append(
                {
                    "step": step,
                    "tool": "local_context_search",
                    "query": retrieval_query,
                    "doc_ids": [doc.doc_id for doc in docs],
                }
            )

        final_docs = list(retrieved_by_id.values())[: max(self.config.top_k, 1) * self.config.max_steps]
        final_prompt = FINAL_TEMPLATE.format(
            context=self._format_context(final_docs), draft=answer_draft, question=query.question
        )
        final_response = self.llm.complete(
            final_prompt,
            system=FINAL_SYSTEM,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        self._add_usage(usage, final_response)
        trace = Trace(
            retrieved_docs=final_docs,
            reasoning_steps=reasoning_steps,
            tool_calls=tool_calls,
            prompt=final_prompt,
            raw_completion=final_response.text,
            token_usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            extra={
                "draft": draft_response.text,
                "draft_parts": draft_parts,
                "generated_queries": generated_queries,
                "revisions": revisions,
                "revised_draft": answer_draft,
            },
        )
        return Answer(text=final_response.text), trace
