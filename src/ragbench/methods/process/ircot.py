"""IRCoT-style iterative retrieval with chain-of-thought.

This adapts the core control flow from Trivedi et al.'s IRCoT codebase to the
local-evidence memory benchmark setting:

retrieve -> generate one CoT sentence -> retrieve using the latest valid
generated sentence -> ... then answer from accumulated evidence. The generated
reasoning is used only to guide intermediate retrieval and is not exposed to
the final reader.

For memory benchmarks, ``chunk_mode='paragraph'`` means using
``sample.context_docs`` exactly as provided by the dataset loader.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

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


def _load_prompt_token_counter(model_name: str | None):
    """Count chat-formatted prompt tokens without loading model weights."""
    if not model_name:
        return None
    model_path = Path(model_name)
    tokenizer_path = model_path / "tokenizer.json"
    config_path = model_path / "tokenizer_config.json"
    if not tokenizer_path.is_file() or not config_path.is_file():
        return None
    try:
        import json

        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        config = json.loads(config_path.read_text())
        template = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True
        ).from_string(config["chat_template"])
        special = {key: config.get(key, "") for key in ("bos_token", "eos_token")}
    except (KeyError, OSError, ImportError, ValueError):
        return None

    def count(system: str, prompt: str) -> int:
        text = template.render(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            add_generation_prompt=True,
            tools=None,
            **special,
        )
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count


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
    model_context_tokens: int | None = 32768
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
        if self.config.model_context_tokens is not None and self.config.model_context_tokens <= 0:
            raise ValueError("model_context_tokens must be positive when enabled")
        self.sentence_splitter = sentence_splitter or _load_sentence_splitter(
            self.config.spacy_model
        )
        self._prompt_token_counter = _load_prompt_token_counter(getattr(llm, "model", None))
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

    def _check_context_budget(self, system: str, prompt: str, reserve: int, stage: str) -> None:
        if self.config.model_context_tokens is None or self._prompt_token_counter is None:
            return
        prompt_tokens = self._prompt_token_counter(system, prompt)
        if prompt_tokens + reserve > self.config.model_context_tokens:
            raise ValueError(
                f"{stage} prompt exceeds model_context_tokens: "
                f"{prompt_tokens} + {reserve} > {self.config.model_context_tokens}"
            )

    def _fit_prompt_to_context(
        self,
        *,
        system: str,
        template: str,
        context: str,
        question: str,
        reasoning: str,
        reserve: int,
        stage: str,
    ) -> tuple[str, bool]:
        """Render a prompt, clipping only its model-facing context if needed.

        Retrieval and trace evidence remain untouched. The clipping is a final
        request-time safeguard for the model context window, analogous to the
        upstream prompt fitting step but without changing the accumulated
        evidence or its document-level trace.
        """

        def render(candidate_context: str) -> str:
            return template.format(
                context=candidate_context,
                question=question,
                reasoning=reasoning,
            )

        prompt = render(context)
        try:
            self._check_context_budget(system, prompt, reserve, stage)
            return prompt, False
        except ValueError:
            if self.config.model_context_tokens is None or self._prompt_token_counter is None:
                raise

        marker = "\n[Evidence truncated to fit the model context window.]"
        if not context.strip():
            raise ValueError(f"{stage} prompt exceeds model_context_tokens and has no context to clip")

        # Find the longest whitespace-boundary prefix that fits. This clips
        # only the serialized context sent to the LLM; retrieved_docs stays
        # complete in the trace.
        low, high = 0, len(context)
        best_prompt: str | None = None
        while low <= high:
            midpoint = (low + high) // 2
            if midpoint == len(context):
                clipped_context = context
            else:
                cut = context.rfind(" ", 0, midpoint)
                cut = midpoint if cut <= 0 else cut
                clipped_context = context[:cut].rstrip() + marker
            candidate = render(clipped_context)
            prompt_tokens = self._prompt_token_counter(system, candidate)
            if prompt_tokens + reserve <= self.config.model_context_tokens:
                best_prompt = candidate
                low = midpoint + 1
            else:
                high = midpoint - 1

        if best_prompt is None:
            raise ValueError(
                f"{stage} prompt exceeds model_context_tokens even after context clipping: "
                f"{self.config.model_context_tokens}"
            )
        return best_prompt, True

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
            cot_body, cot_context_truncated = self._fit_prompt_to_context(
                system=self.config.cot_system_prompt,
                template=self.config.cot_prompt_template,
                context=context,
                question=query.question,
                reasoning=reasoning or "(none)",
                reserve=self.config.max_tokens_per_step,
                stage="CoT",
            )
            resp = self.llm.complete(
                cot_body,
                system=self.config.cot_system_prompt,
                max_tokens=self.config.max_tokens_per_step,
                temperature=self.config.temperature,
                stop=["\n"],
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
        # The intermediate CoT is a retrieval aid only. Keep the final reader
        # evidence-only, matching the upstream IRCoT reader behavior while
        # retaining the memory-domain chat prompt and transport.
        final_body, reader_context_truncated = self._fit_prompt_to_context(
            system=self.config.answer_system_prompt,
            template=self.config.answer_prompt_template,
            context=context,
            question=query.question,
            # Preserve compatibility with custom templates that still contain
            # {reasoning}, but never expose the generated reasoning to the
            # final reader.
            reasoning="",
            reserve=self.config.max_answer_tokens,
            stage="reader",
        )
        final_resp = self.llm.complete(
            final_body,
            system=self.config.answer_system_prompt,
            max_tokens=self.config.max_answer_tokens,
            temperature=self.config.temperature,
            stop=["\n"],
        )
        prompt_tokens += final_resp.prompt_tokens
        completion_tokens += final_resp.completion_tokens
        raw_generations.append("FINAL: " + final_resp.text)

        raw_answer = final_resp.text.strip()
        match = ANSWER_PATTERN.match(raw_answer)
        final_answer = match.group(1) if match else raw_answer
        if final_answer.endswith("."):
            final_answer = final_answer[:-1]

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
                "prompt_context_truncated": {
                    "cot": cot_context_truncated,
                    "reader": reader_context_truncated,
                },
                **self._last_prepare_stats,
            },
        )
        return Answer(text=final_answer), trace
