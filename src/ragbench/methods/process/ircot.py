"""IRCoT-style iterative retrieval with chain-of-thought.

This adapts the core control flow from Trivedi et al.'s IRCoT codebase to the
local-evidence memory benchmark setting:

retrieve -> generate one CoT sentence -> retrieve using that sentence -> ...
then answer from accumulated evidence and generated reasoning.

For memory benchmarks, ``chunk_mode='paragraph'`` means using
``sample.context_docs`` exactly as provided by the dataset loader.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ...retrievers.dense import DenseRetriever


COT_SYSTEM = (
    "You are an iterative retrieval question-answering assistant. Generate one "
    "short factual reasoning sentence at a time from the provided conversation "
    "history context. If the final answer is clear, end the sentence with "
    "'So the answer is: <answer>'."
)

COT_TEMPLATE = """Conversation history context:
{context}

Question: {question}
Reasoning so far: {reasoning}

Generate exactly one next factual reasoning sentence. If enough evidence is available, include "So the answer is: <answer>"."""

ANSWER_SYSTEM = (
    "You are a precise question-answering assistant. Use ONLY the provided "
    "conversation history context to answer. If the answer is a named entity, "
    "date, number, or short phrase, reply with that span only. If the provided "
    "history does not contain enough information, answer as specifically as "
    "possible from the available history and do not introduce unrelated outside facts."
)

ANSWER_TEMPLATE = """Conversation history context:
{context}

Reasoning:
{reasoning}

Question: {question}
Answer:"""

ANSWER_RE = re.compile(r"(?:so\s+)?the answer is:?\s*(.*?)(?:\.|$)", re.IGNORECASE | re.DOTALL)


def _first_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return ""
    answer_match = ANSWER_RE.search(text)
    if answer_match:
        return text[: answer_match.end()].strip()
    match = re.search(r"(?<=[.!?])\s+", text)
    if match:
        return text[: match.start()].strip()
    return text


def _extract_answer(text: str) -> str | None:
    match = ANSWER_RE.search(text.strip())
    if not match:
        return None
    answer = match.group(1).strip()
    answer = re.sub(r"\s+", " ", answer)
    answer = answer.strip(" .\"'")
    return answer or None


@dataclass
class IRCoTConfig:
    method_name: str = "ircot_rag"
    top_k: int = 10
    max_steps: int = 4
    max_context_docs: int = 15
    chunk_mode: str = "paragraph"
    max_tokens_per_step: int = 96
    max_answer_tokens: int = 128
    temperature: float = 0.0
    cot_system_prompt: str = COT_SYSTEM
    cot_prompt_template: str = COT_TEMPLATE
    answer_system_prompt: str = ANSWER_SYSTEM
    answer_prompt_template: str = ANSWER_TEMPLATE


class IRCoTRAG(RAGMethod):
    name = "ircot_rag"
    requires_corpus_index = False

    def __init__(
        self,
        retriever: DenseRetriever,
        llm: LLMClient,
        config: IRCoTConfig | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.config = config or IRCoTConfig()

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
        self.retriever.index_documents(self._chunk(sample.context_docs))

    def _format_context(self, docs: list[Document]) -> str:
        parts: list[str] = []
        for i, doc in enumerate(docs, start=1):
            title = doc.title or doc.doc_id
            parts.append(f"[{i}] Title: {title}\n{doc.text}")
        return "\n\n".join(parts)

    def _merge_docs(self, current: list[Document], new_docs: list[Document]) -> list[Document]:
        seen = {d.doc_id for d in current}
        merged = list(current)
        for doc in new_docs:
            if doc.doc_id in seen:
                continue
            merged.append(doc)
            seen.add(doc.doc_id)
            if len(merged) >= self.config.max_context_docs:
                break
        return merged

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        retrieved: list[Document] = []
        retrieval_rounds: list[dict] = []
        reasoning_steps: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        raw_generations: list[str] = []
        answer: str | None = None

        retrieval_query = query.question
        for step in range(1, self.config.max_steps + 1):
            docs = self.retriever.search(retrieval_query, top_k=self.config.top_k)
            retrieved = self._merge_docs(retrieved, docs)
            retrieval_rounds.append(
                {
                    "step": step,
                    "query": retrieval_query,
                    "doc_ids": [d.doc_id for d in docs],
                    "scores": [d.score for d in docs],
                }
            )

            context = self._format_context(retrieved)
            reasoning = " ".join(reasoning_steps).strip()
            cot_prompt = self.config.cot_prompt_template.format(
                context=context,
                question=query.question,
                reasoning=reasoning or "(none)",
            )
            resp = self.llm.complete(
                cot_prompt,
                system=self.config.cot_system_prompt,
                max_tokens=self.config.max_tokens_per_step,
                temperature=self.config.temperature,
            )
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens

            sentence = _first_sentence(resp.text)
            raw_generations.append(resp.text)
            if not sentence:
                break
            reasoning_steps.append(sentence)

            answer = _extract_answer(sentence)
            if answer:
                break

            retrieval_query = sentence

        context = self._format_context(retrieved)
        reasoning = " ".join(reasoning_steps).strip()
        final_prompt = self.config.answer_prompt_template.format(
            context=context,
            reasoning=reasoning or "(none)",
            question=query.question,
        )
        final_resp = self.llm.complete(
            final_prompt,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.max_answer_tokens,
            temperature=self.config.temperature,
        )
        prompt_tokens += final_resp.prompt_tokens
        completion_tokens += final_resp.completion_tokens
        raw_generations.append("FINAL: " + final_resp.text)

        final_answer = (answer or final_resp.text).strip()
        final_answer = final_answer.strip(" .\"'")

        total_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            retrieved_docs=retrieved,
            reasoning_steps=reasoning_steps,
            tool_calls=retrieval_rounds,
            prompt=final_prompt,
            raw_completion="\n\n".join(raw_generations),
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "top_k": self.config.top_k,
                "max_steps": self.config.max_steps,
                "max_context_docs": self.config.max_context_docs,
                "retrieval_rounds": retrieval_rounds,
            },
        )
        return Answer(text=final_answer), trace
