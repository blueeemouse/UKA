"""IRCoT-style iterative retrieval with chain-of-thought.

This adapts the core control flow from Trivedi et al.'s IRCoT codebase to the
local-evidence memory benchmark setting:

retrieve -> generate one CoT sentence -> retrieve using the latest valid
generated sentence -> ... then answer from accumulated evidence and generated
reasoning.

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
from ...retrievers.bm25 import BM25Retriever
from .ircot_source_helpers import (
    is_para_closely_matching,
    remove_reasoning_sentences,
    remove_wh_words,
)

COT_SYSTEM = (
    "You are an iterative retrieval question-answering assistant. Generate one "
    "short factual reasoning sentence at a time from the provided conversation "
    "history context. Follow the question-and-answer reasoning format and use "
    "only the supplied context. When the answer is ready, you may finish with "
    "'So the answer is: ...'."
)

COT_TEMPLATE = """Conversation history context:
{context}

Q: {question}
A: {reasoning}

Generate exactly one next factual reasoning sentence that helps answer the question. If the answer is ready, end the sentence with "So the answer is: <answer>."""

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

ANSWER_PATTERN = re.compile(r".* answer is:? (.*)\.?", re.IGNORECASE)


def _first_sentence(text: str) -> str:
    """Fallback sentence splitting for environments without the spaCy model."""
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return ""
    match = re.search(r"(?<=[.!?])\s+", text)
    if match:
        return text[: match.start()].strip()
    return text


def _retrieval_query(question: str, generated_sentences: list[str]) -> str:
    """Use the latest valid generated sentence, falling back to the question."""
    valid_sentences = remove_reasoning_sentences(generated_sentences)
    candidate = valid_sentences[-1].strip() if valid_sentences else question
    return remove_wh_words(candidate)


def _has_answer_marker(sentence: str) -> bool:
    return bool(ANSWER_PATTERN.match(sentence.strip()))


def _load_sentence_splitter(model_name: str):
    """Load upstream's spaCy splitter, with a dependency-light spaCy fallback."""
    try:
        import importlib

        import spacy

        package = importlib.import_module(model_name)
        nlp = package.load()
    except (ImportError, OSError):
        try:
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
        except (NameError, UnboundLocalError):
            # Keep minimal environments without spaCy usable for unit tests.
            def fallback(text: str) -> list[str]:
                sentence = _first_sentence(text)
                return [sentence] if sentence else []

            return fallback
    return lambda text: [sentence.text for sentence in nlp(text).sents]


@dataclass
class IRCoTConfig:
    method_name: str = "ircot"
    top_k: int = 10
    max_steps: int = 10
    max_context_docs: int = 15
    chunk_mode: str = "paragraph"
    max_tokens_per_step: int = 300
    max_answer_tokens: int = 128
    temperature: float = 0.0
    spacy_model: str = "en_core_web_sm"
    cot_system_prompt: str = COT_SYSTEM
    cot_prompt_template: str = COT_TEMPLATE
    answer_system_prompt: str = ANSWER_SYSTEM
    answer_prompt_template: str = ANSWER_TEMPLATE


class IRCoTRAG(RAGMethod):
    name = "ircot"
    requires_corpus_index = False

    def __init__(
        self,
        retriever: BM25Retriever,
        llm: LLMClient,
        config: IRCoTConfig | None = None,
        *,
        sentence_splitter=None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.config = config or IRCoTConfig()
        if self.config.chunk_mode != "paragraph":
            raise ValueError("Memory IRCoT operates on paragraph/document chunks")
        if min(self.config.top_k, self.config.max_steps, self.config.max_context_docs) <= 0:
            raise ValueError("Retrieval and context budgets must be positive")
        self.sentence_splitter = sentence_splitter or _load_sentence_splitter(
            self.config.spacy_model
        )
        self._last_prepare_stats: dict[str, object] = {}

    def _chunk(self, docs: list[Document]) -> list[Document]:
        return list(docs)

    def prepare_sample(self, sample: Sample) -> None:
        chunks = self._chunk(sample.context_docs)
        self.retriever.index_documents(chunks)
        self._last_prepare_stats = {
            "prepare_document_count": len(sample.context_docs),
            "prepare_chunk_count": len(chunks),
            "prepare_token_usage_available": False,
            "prepare_token_usage_source": "not_applicable",
            "prepare_llm_call_count": 0,
            "prepare_llm_prompt_tokens": None,
            "prepare_llm_completion_tokens": None,
            "prepare_llm_total_tokens": None,
        }

    def _format_context(self, docs: list[Document]) -> str:
        parts: list[str] = []
        for i, doc in enumerate(docs, start=1):
            title = doc.title or doc.doc_id
            parts.append(f"[{i}] Title: {title}\n{doc.text}")
        return "\n\n".join(parts)

    def _merge_docs(self, current: list[Document], new_docs: list[Document]) -> list[Document]:
        merged = list(current)
        titles = [d.title or d.doc_id for d in merged]
        paragraphs = [d.text for d in merged]
        for doc in new_docs:
            if len(merged) >= self.config.max_context_docs:
                break
            if len(doc.text.split(" ")) > 600:
                continue
            title = doc.title or doc.doc_id
            if is_para_closely_matching(titles, paragraphs, title, doc.text):
                continue
            merged.append(doc)
            titles.append(title)
            paragraphs.append(doc.text)
        return merged

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        retrieved: list[Document] = []
        retrieval_rounds: list[dict] = []
        reasoning_steps: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        raw_generations: list[str] = []
        stop_reason = "max_steps"

        retrieval_query = _retrieval_query(query.question, [])
        for step in range(1, self.config.max_steps + 1):
            docs = self.retriever.search(retrieval_query, top_k=self.config.top_k)
            before_doc_ids = {d.doc_id for d in retrieved}
            retrieved = self._merge_docs(retrieved, docs)
            retrieval_rounds.append(
                {
                    "step": step,
                    "query": retrieval_query,
                    "doc_ids": [d.doc_id for d in docs],
                    "scores": [d.score for d in docs],
                    "new_doc_ids": [
                        d.doc_id for d in retrieved if d.doc_id not in before_doc_ids
                    ],
                    "context_doc_count": len(retrieved),
                }
            )

            context = self._format_context(retrieved)
            reasoning = " ".join(reasoning_steps).strip()
            cot_body = self.config.cot_prompt_template.format(
                context=context,
                question=query.question,
                reasoning=reasoning or "(none)",
            )
            resp = self.llm.complete(
                cot_body,
                system=self.config.cot_system_prompt,
                max_tokens=self.config.max_tokens_per_step,
                temperature=self.config.temperature,
            )
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens

            sentences = self.sentence_splitter(resp.text.strip())
            sentence = sentences[0].strip() if sentences else ""
            raw_generations.append(resp.text)
            if not sentence:
                stop_reason = "empty_generation"
                break

            reasoning_steps.append(sentence)
            if _has_answer_marker(sentence):
                stop_reason = "answer_marker"
                break

            if step < self.config.max_steps:
                retrieval_query = _retrieval_query(query.question, reasoning_steps)

        context = self._format_context(retrieved)
        reasoning = " ".join(reasoning_steps).strip()
        final_body = self.config.answer_prompt_template.format(
            context=context,
            question=query.question,
            reasoning=reasoning or "(none)",
        )
        final_resp = self.llm.complete(
            final_body,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.max_answer_tokens,
            temperature=self.config.temperature,
        )
        prompt_tokens += final_resp.prompt_tokens
        completion_tokens += final_resp.completion_tokens
        raw_generations.append("FINAL: " + final_resp.text)

        raw_answer = final_resp.text.strip()
        match = ANSWER_PATTERN.match(raw_answer)
        final_answer = match.group(1) if match else raw_answer
        if final_answer.endswith("."):
            final_answer = final_answer[:-1]
        final_answer = final_answer.strip(" .\"'")

        total_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            retrieved_docs=retrieved,
            reasoning_steps=reasoning_steps,
            tool_calls=retrieval_rounds,
            prompt=final_body,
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
                "stop_reason": stop_reason,
                "cot_step_count": len(reasoning_steps),
                **self._last_prepare_stats,
            },
        )
        return Answer(text=final_answer), trace
