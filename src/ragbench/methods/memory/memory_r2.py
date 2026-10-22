"""Memory-R2 adapter using the released LoGo-GRPO memory-manager checkpoint.

The manager is served through an :class:`LLMClient`; configure that client with
``ahmedehabb/Memory-R2`` (or a local copy). The final answer is a separate call
through the framework-injected answer client; experiment configs may point both
clients at the same model service.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from .document_qa import (
    DOCUMENT_QA_ANSWER_PROMPT,
    DOCUMENT_QA_SYSTEM_PROMPT,
    MSRS_STORY_ANSWER_PROMPT,
    MSRS_STORY_ANSWER_SYSTEM_PROMPT,
    format_document_qa_context,
)
from .memory_r2_upstream_prompts import MEMORY_EXECUTOR_PROMPT, MEMORY_REASONER_PROMPT

MEMORY_BENCH_ANSWER_SYSTEM = (
    "You are a helpful assistant that can read the context and memorize it "
    "for future retrieval."
)
MEMORY_BENCH_ANSWER_PROMPT = (
    "The retrieved memories below are chat history between you and a user. "
    "Based on that history, answer the question as concisely as you can, "
    "using a single phrase if possible.\n\n"
    "Retrieved memories:\n{memories}\n\n{question}\n\nAnswer:"
)
DOCUMENT_QA_REASONER_PROMPT = """You are extracting reference facts for downstream question answering, not personal memories from a conversation.

Input is a JSON list of source records. Each record has `speaker` (the document/source label), `text` (reference content), and `dia_id` (source identifier).

Extract explicit, useful facts from the source text. Preserve names, dates, quantities, relations, and qualifiers. Each fact must be self-contained, atomic, supported by the source, and no more than 20 words. Do not infer facts or create user preferences. Copy `speaker` and `dia_id` exactly from the source record. If a record contains no useful facts, skip it.

Return only valid JSON in this form: {\"facts\":[{\"speaker\":\"source label\",\"dia_id\":\"source id\",\"fact\":\"one explicit source-supported fact\"}]}"""


@dataclass
class MemoryR2Config:
    method_name: str = "memory_r2"
    manager_model: str = "/raid5/lhz/models/Memory-R2"
    manager_base_url: str = "http://localhost:8015/v1"
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    memory_embedding_device: str = "cuda"
    chunk_turns: int = 0
    max_chunks_per_session: int = 4
    candidate_top_k: int = 20
    operation_similarity_threshold: float = 0.1
    # Shared answer-stage retrieval budget; keep this aligned with other memory methods.
    top_k: int = 10
    retrieval_similarity_threshold: float = 0.0
    extraction_max_tokens: int = 2048
    operation_max_tokens: int = 1024
    answer_max_tokens: int = 128
    answer_prompt_profile: str = "memory_benchmark"
    temperature: float = 0.0
    show_ingest_progress: bool = True


def _json_object(text: str) -> dict[str, Any]:
    """Parse a model JSON object while tolerating fenced output."""
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    if start < 0:
        return {}
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(raw[start:], start):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(raw[start : index + 1])
                    return value if isinstance(value, dict) else {}
                except json.JSONDecodeError:
                    return {}
    return {}


class MemoryR2MemoryMethod(RAGMethod):
    """Run the released Memory-R2 manager and use its memory store for QA."""

    name = "memory_r2"
    requires_corpus_index = False
    requires_manager_llm = True
    # This adapter consumes the released RL checkpoint; no training occurs at runtime.
    requires_training = False

    def __init__(self, config: MemoryR2Config, answer_llm: LLMClient, manager_llm: LLMClient, embedder: Any | None = None):
        self.config = config
        self.answer_llm = answer_llm
        self.manager_llm = manager_llm
        self._embedder = embedder
        self._memories: list[dict[str, Any]] = []
        self._current_sample_id: str | None = None
        self._manager_prompt_tokens = 0
        self._manager_completion_tokens = 0
        self._manager_call_count = 0
        self._manager_latency_ms = 0.0
        self._last_prepare_stats: dict[str, Any] = {}

    def _manager_complete(self, prompt: str, system: str, max_tokens: int) -> str:
        started = time.perf_counter()
        response = self.manager_llm.complete(prompt, system=system, max_tokens=max_tokens, temperature=self.config.temperature)
        self._manager_call_count += 1
        self._manager_latency_ms += (time.perf_counter() - started) * 1000.0
        self._manager_prompt_tokens += int(response.prompt_tokens or 0)
        self._manager_completion_tokens += int(response.completion_tokens or 0)
        return response.text or ""

    @staticmethod
    def _turn(turn: dict[str, Any], index: int) -> dict[str, str]:
        session_id = str(turn.get("session_id") or "session")
        dia_id = str(turn.get("turn_id") or f"{session_id}:{index}")
        return {
            "speaker": str(turn.get("speaker") or turn.get("role") or "Unknown"),
            "text": str(turn.get("content") or "").strip(),
            "dia_id": dia_id,
            "session_id": session_id,
            "session_time": str(turn.get("timestamp") or ""),
        }

    def _related_memory_ids(self, fact: str) -> list[str]:
        if not self._memories:
            return []
        vectors = self._encode([fact, *[str(memory["content"]) for memory in self._memories]])
        query, memory_vectors = vectors[0], vectors[1:]
        ranked = sorted(((float(query @ vector), str(memory["memory_id"])) for vector, memory in zip(memory_vectors, self._memories)), reverse=True)
        return [memory_id for score, memory_id in ranked[: self.config.candidate_top_k] if score >= self.config.operation_similarity_threshold]

    def _encode(self, texts: list[str]):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(
                self.config.memory_embedding_model,
                device=self.config.memory_embedding_device,
            )
        vectors = self._embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return vectors

    def _extract_facts(self, turns: list[dict[str, str]]) -> list[dict[str, str]]:
        reasoner_prompt = (
            MEMORY_REASONER_PROMPT
            if self.config.answer_prompt_profile == "memory_benchmark"
            else DOCUMENT_QA_REASONER_PROMPT
        )
        payload = _json_object(self._manager_complete(json.dumps(turns, ensure_ascii=False), reasoner_prompt, self.config.extraction_max_tokens))
        facts: list[dict[str, str]] = []
        known_ids = {turn["dia_id"] for turn in turns}
        for item in payload.get("facts", []):
            if not isinstance(item, dict):
                continue
            fact, speaker, dia_id = (str(item.get(key) or "").strip() for key in ("fact", "speaker", "dia_id"))
            if fact and speaker and dia_id in known_ids:
                facts.append({"speaker": speaker, "dia_id": dia_id, "fact": fact})
        return facts

    def _apply_operations(self, operations: list[Any], turns: list[dict[str, str]]) -> int:
        existing = {str(memory["memory_id"]): memory for memory in self._memories}
        timestamp_by_id = {turn["dia_id"]: turn["session_time"] for turn in turns}
        applied = 0
        for item in operations:
            if not isinstance(item, dict):
                continue
            operation = str(item.get("operation") or "").upper()
            memory_id = str(item.get("memory_id") or "")
            content = " ".join(str(item.get("content") or "").split())
            dia_id = str(item.get("dia_id") or "")
            if operation == "INSERT" and content and item.get("speaker") and len(content.split()) <= 20:
                session_time = timestamp_by_id.get(dia_id, "")
                self._memories.append({"memory_id": uuid.uuid4().hex[:12], "speaker": str(item["speaker"]), "content": content, "dia_ids": [dia_id] if dia_id else [], "session_time": session_time, "session_times": [session_time] if session_time else []})
                applied += 1
            elif operation == "UPDATE" and memory_id in existing and content and len(content.split()) <= 20:
                memory = existing[memory_id]
                memory["content"] = content
                if dia_id and dia_id not in memory["dia_ids"]:
                    memory["dia_ids"].append(dia_id)
                session_time = timestamp_by_id.get(dia_id, "")
                if session_time:
                    memory.setdefault("session_times", [memory.get("session_time", "")] if memory.get("session_time") else [])
                    if session_time not in memory["session_times"]:
                        memory["session_times"].append(session_time)
                applied += 1
            elif operation == "DELETE" and memory_id in existing:
                self._memories.remove(existing[memory_id])
                existing.pop(memory_id)
                applied += 1
        return applied

    def prepare_sample(self, sample: Sample) -> None:
        started = time.perf_counter()
        self._current_sample_id = sample.sample_id or sample.qid
        self._memories = []
        self._manager_prompt_tokens = self._manager_completion_tokens = 0
        self._manager_call_count = 0
        self._manager_latency_ms = 0.0
        turns = self._sample_turns(sample)
        operations_applied = 0
        for session_turns in self._sessions(turns):
            chunks = self._chunks(session_turns)
            for chunk in chunks:
                facts = self._extract_facts(chunk)
                if not facts:
                    continue
                executor_facts = [{**fact, "related_memory_ids": self._related_memory_ids(fact["fact"])} for fact in facts]
                request = {"memories": self._memories, "facts": executor_facts}
                payload = _json_object(self._manager_complete(json.dumps(request, ensure_ascii=False), MEMORY_EXECUTOR_PROMPT, self.config.operation_max_tokens))
                operations_applied += self._apply_operations(payload.get("operations", []), chunk)
        self._last_prepare_stats = {
            "prepare_latency_ms": (time.perf_counter() - started) * 1000.0,
            "n_memories": len(self._memories),
            "memory_operations_applied": operations_applied,
            "prepare_token_usage_available": True,
            "prepare_llm_call_count": self._manager_call_count,
            "prepare_llm_latency_ms": self._manager_latency_ms,
            "prepare_llm_prompt_tokens": self._manager_prompt_tokens,
            "prepare_llm_completion_tokens": self._manager_completion_tokens,
            "prepare_llm_total_tokens": self._manager_prompt_tokens + self._manager_completion_tokens,
            # Keep method-specific names for existing trace consumers.
            "memory_llm_prompt_tokens": self._manager_prompt_tokens,
            "memory_llm_completion_tokens": self._manager_completion_tokens,
            "memory_llm_total_tokens": self._manager_prompt_tokens + self._manager_completion_tokens,
            "reasoner_prompt_profile": (
                "memory_r2_upstream"
                if self.config.answer_prompt_profile == "memory_benchmark"
                else "document_qa_source_facts"
            ),
        }

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        started = time.perf_counter()
        vectors = self._encode([query.question, *[str(memory["content"]) for memory in self._memories]]) if self._memories else []
        ranked = sorted(((float(vectors[0] @ vector), memory) for vector, memory in zip(vectors[1:], self._memories)), key=lambda value: value[0], reverse=True)
        selected = [memory for score, memory in ranked[: self.config.top_k] if score >= self.config.retrieval_similarity_threshold]
        if not selected:
            selected = [memory for _score, memory in ranked[: self.config.top_k]]
        docs = [Document(doc_id=str(memory["memory_id"]), text=str(memory["content"]), metadata={"source": "memory_r2", "speaker": memory["speaker"], "dia_ids": list(memory["dia_ids"]), "session_time": memory["session_time"], "session_times": list(memory.get("session_times") or [])}) for memory in selected]
        profile = self.config.answer_prompt_profile
        if profile == "memory_benchmark":
            context_parts = []
            for index, doc in enumerate(docs, start=1):
                metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
                speaker = str(metadata.get("speaker") or "Unknown")
                times = metadata.get("session_times") or ([metadata["session_time"]] if metadata.get("session_time") else [])
                time_label = f"; Session time: {', '.join(str(value) for value in times)}" if times else ""
                context_parts.append(f"[{index}] Speaker: {speaker}{time_label}\nMemory: {doc.text}")
            context = "\n\n".join(context_parts)
            prompt = MEMORY_BENCH_ANSWER_PROMPT.format(memories=context, question=query.question)
            system = MEMORY_BENCH_ANSWER_SYSTEM
        elif profile in {"document_qa", "msrs_story_long_form"}:
            context = format_document_qa_context(docs)
            if profile == "msrs_story_long_form":
                prompt = MSRS_STORY_ANSWER_PROMPT.format(context=context, question=query.question)
                system = MSRS_STORY_ANSWER_SYSTEM_PROMPT
            else:
                prompt = DOCUMENT_QA_ANSWER_PROMPT.format(context=context, question=query.question)
                system = DOCUMENT_QA_SYSTEM_PROMPT
        else:
            raise ValueError(f"Unsupported Memory-R2 answer_prompt_profile: {profile!r}")
        response = self.answer_llm.complete(prompt, system=system, max_tokens=self.config.answer_max_tokens, temperature=self.config.temperature)
        trace = Trace(retrieved_docs=docs, prompt=prompt, raw_completion=response.text, token_usage={"prompt_tokens": int(response.prompt_tokens or 0), "completion_tokens": int(response.completion_tokens or 0)}, latency_ms=(time.perf_counter() - started) * 1000.0, reasoning_steps=[f"Memory-R2 retrieved {len(docs)} stored facts"], extra={"n_retrieved": len(docs), "answer_prompt_profile": profile, **self._last_prepare_stats})
        return Answer(text=(response.text or "").strip()), trace

    @staticmethod
    def _sessions(turns: list[dict[str, str]]) -> list[list[dict[str, str]]]:
        sessions: dict[str, list[dict[str, str]]] = {}
        for turn in turns:
            sessions.setdefault(turn["session_id"], []).append(turn)
        return list(sessions.values())

    def _chunks(self, turns: list[dict[str, str]]) -> list[list[dict[str, str]]]:
        if self.config.chunk_turns > 0:
            return [turns[index:index + self.config.chunk_turns] for index in range(0, len(turns), self.config.chunk_turns)]
        size = max(1, (len(turns) + self.config.max_chunks_per_session - 1) // self.config.max_chunks_per_session)
        return [turns[index:index + size] for index in range(0, len(turns), size)]

    def _sample_turns(self, sample: Sample) -> list[dict[str, str]]:
        """Use dialogue turns for memory benchmarks and source documents for document QA."""
        if sample.conversation_turns:
            return [
                self._turn(turn, index)
                for index, turn in enumerate(sample.conversation_turns)
                if str(turn.get("content") or "").strip()
            ]
        turns = []
        for index, document in enumerate(sample.context_docs):
            text = str(document.text or "").strip()
            if not text:
                continue
            metadata = document.metadata or {}
            turns.append(
                {
                    "speaker": str(metadata.get("speaker") or document.title or "Document"),
                    "text": text,
                    "dia_id": str(document.doc_id or f"{sample.qid}:doc:{index}"),
                    "session_id": str(metadata.get("session_id") or "documents"),
                    "session_time": str(metadata.get("timestamp") or ""),
                }
            )
        return turns
