"""Rerank RAG: retrieve -> cross-encoder rerank -> generate.

For memory benchmarks, ``chunk_mode='paragraph'`` means using
``sample.context_docs`` exactly as provided by the dataset loader.
First retrieves a broader candidate set (``retrieve_top_k``) via dense
retrieval, then rescores each candidate with a cross-encoder and keeps
only the top ``rerank_top_k`` for generation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever
from ...retrievers.reranker import CrossEncoderReranker
from ..prepare_metadata import no_llm_prepare_metadata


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
class RerankRAGConfig:
    method_name: str = "rerank_rag"
    retrieve_top_k: int = 20
    rerank_top_k: int = 10
    chunk_mode: str = "paragraph"
    max_tokens: int = 128
    temperature: float = 0.0
    system_prompt: str = DEFAULT_SYSTEM
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE


class RerankRAG(RAGMethod):
    name = "rerank_rag"
    requires_corpus_index = False

    def __init__(
        self,
        retriever: DenseRetriever,
        reranker: CrossEncoderReranker,
        llm: LLMClient,
        config: RerankRAGConfig | None = None,
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.config = config or RerankRAGConfig()

    def _chunk(self, docs: list[Document]) -> list[Document]:
        if self.config.chunk_mode == "paragraph":
            return list(docs)
        if self.config.chunk_mode == "sentence":
            chunks: list[Document] = []
            for d in docs:
                sents = d.metadata.get("sentences") or [d.text]
                for i, s in enumerate(sents):
                    s = (s or "").strip()
                    if not s:
                        continue
                    chunks.append(
                        Document(
                            doc_id=f"{d.doc_id}::{i}",
                            text=s,
                            title=d.title,
                            metadata={"parent_doc_id": d.doc_id, "sent_id": i},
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
        for i, d in enumerate(docs, start=1):
            title = d.title or d.doc_id
            parts.append(f"[{i}] Title: {title}\n{d.text}")
        return "\n\n".join(parts)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()

        candidates = self.retriever.search(
            query.question, top_k=self.config.retrieve_top_k
        )

        rerank_t0 = time.perf_counter()
        reranked = self.reranker.rerank(
            query.question, candidates, top_k=self.config.rerank_top_k
        )
        rerank_ms = (time.perf_counter() - rerank_t0) * 1000.0

        context_str = self._format_context(reranked)
        prompt = self.config.prompt_template.format(
            context=context_str, question=query.question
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
            retrieved_docs=reranked,
            prompt=prompt,
            raw_completion=resp.text,
            token_usage={
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "llm_latency_ms": llm_ms,
                "rerank_latency_ms": rerank_ms,
                "candidates_before_rerank": len(candidates),
                "candidates_after_rerank": len(reranked),
            },
        )
        return Answer(text=resp.text), trace
