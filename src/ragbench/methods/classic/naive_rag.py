"""Naive RAG: chunk -> embed -> top-k retrieve -> prompt -> generate.

For memory benchmarks, ``chunk_mode='paragraph'`` means using
``sample.context_docs`` exactly as provided by the dataset loader. The LOCOMO
and LongMemEval loaders currently expose turn-level ``context_docs``, so this
corresponds to turn-level retrieval over the current sample's history.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ..prepare_metadata import no_llm_prepare_metadata
from ...retrievers.dense import DenseRetriever


DEFAULT_SYSTEM = (
    "You are a precise question-answering assistant. Use ONLY the provided "
    "conversation history context to answer. If the answer is a named entity, "
    "date, number, or short phrase, reply with that span only. If the provided "
    "history does not contain enough information, answer as specifically as "
    "possible from the available history and do not introduce unrelated outside facts."
)

DEFAULT_PROMPT_TEMPLATE = """Conversation history context:
{context}

Question: {question}
Answer:"""


@dataclass
class NaiveRAGConfig:
    method_name: str = "naive_rag"
    top_k: int = 5
    chunk_mode: str = "paragraph"  # "paragraph" uses loader-provided context_docs.
    max_tokens: int = 128
    temperature: float = 0.0
    system_prompt: str = DEFAULT_SYSTEM
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE


class NaiveRAG(RAGMethod):
    name = "naive_rag"
    requires_corpus_index = False

    def __init__(
        self,
        retriever: DenseRetriever,
        llm: LLMClient,
        config: NaiveRAGConfig | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.config = config or NaiveRAGConfig()

    def _chunk(self, docs: list[Document]) -> list[Document]:
        if self.config.chunk_mode == "paragraph":
            return list(docs)
        if self.config.chunk_mode == "sentence":
            chunks: list[Document] = []
            for doc in docs:
                sents = doc.metadata.get("sentences") or [doc.text]
                for idx, sent in enumerate(sents):
                    sent = str(sent or "").strip()
                    if not sent:
                        continue
                    chunks.append(
                        Document(
                            doc_id=f"{doc.doc_id}::{idx}",
                            text=sent,
                            title=doc.title,
                            metadata={"parent_doc_id": doc.doc_id, "sent_id": idx},
                        )
                    )
            return chunks
        raise ValueError(f"Unknown chunk_mode: {self.config.chunk_mode}")

    def prepare_sample(self, sample: Sample) -> None:
        chunks = self._chunk(sample.context_docs)
        self.retriever.index_documents(chunks)
        self._last_prepare_stats = no_llm_prepare_metadata(
            prepare_document_count=len(sample.context_docs),
            prepare_chunk_count=len(chunks),
        )

    def _format_context(self, docs: list[Document]) -> str:
        parts: list[str] = []
        for idx, doc in enumerate(docs, start=1):
            title = doc.title or doc.doc_id
            parts.append(f"[{idx}] Title: {title}\n{doc.text}")
        return "\n\n".join(parts)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()

        retrieved = self.retriever.search(query.question, top_k=self.config.top_k)
        context_str = self._format_context(retrieved)
        prompt = self.config.prompt_template.format(
            context=context_str,
            question=query.question,
        )

        llm_t0 = time.perf_counter()
        resp = self.llm.complete(
            prompt,
            system=self.config.system_prompt,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            retrieved_docs=retrieved,
            prompt=prompt,
            raw_completion=resp.text,
            token_usage={
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "llm_latency_ms": llm_ms,
                "chunk_mode": self.config.chunk_mode,
                "top_k": self.config.top_k,
                "n_retrieved": len(retrieved),
            },
        )
        return Answer(text=resp.text), trace
