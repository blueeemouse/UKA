from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient
from ._mem0_usage import empty_mem0_usage, format_mem0_ingest_stats, install_mem0_usage_tracker


DEFAULT_ANSWER_PROMPT = """You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories.

# CONTEXT:
You have access to memories from two speakers in a conversation. These memories contain timestamped information that may be relevant to answering the question.

# INSTRUCTIONS:
1. Carefully analyze all provided memories from both speakers.
2. Pay special attention to timestamps to determine the answer.
3. If the question asks about a specific event or fact, look for direct evidence in the memories.
4. If memories contain contradictory information, prioritize the most recent memory.
5. If the answer involves a relative time reference, convert it to a concrete date or year.
6. Focus only on the content of the memories from both speakers.
7. The answer should be less than 5-6 words. Do not include reasoning.

Memories for user {speaker_a}:

{speaker_a_memories}

Memories for user {speaker_b}:

{speaker_b_memories}

Question: {question}

Answer:"""


@dataclass
class Mem0Config:
    memory_dir: str
    top_k: int = 10
    batch_size: int = 2
    infer: bool = True
    enable_graph: bool = False
    method_name: str = "mem0"
    memory_llm_provider: str = "vllm"
    memory_llm_model: str = "Qwen/Qwen2.5-72B-Instruct-AWQ"
    memory_llm_api_key: str = "EMPTY"
    memory_llm_base_url: str = "http://localhost:8000/v1"
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    memory_embedding_dim: int = 384
    answer_max_tokens: int = 128
    temperature: float = 0.0
    prompt_template: str = DEFAULT_ANSWER_PROMPT
    reset_on_init: bool = False


class Mem0MemoryMethod(RAGMethod):
    name = "mem0"
    requires_corpus_index = False

    def __init__(self, config: Mem0Config, answer_llm: LLMClient):
        self.config = config
        self.memory = None
        self.answer_llm = answer_llm
        self._current_sample_id: str | None = None
        self._current_speaker_a: str | None = None
        self._current_speaker_b: str | None = None
        self._last_prepare_stats: dict[str, Any] = {}
        self._source_map: dict[str, list[str]] = {}
        self._memory_llm_usage_tracker = None

    def _create_memory_runtime(self, config: Mem0Config):
        from mem0 import Memory

        memory_dir = Path(config.memory_dir)
        memory_dir.mkdir(parents=True, exist_ok=True)
        faiss_dir = memory_dir / "faiss"
        faiss_dir.mkdir(parents=True, exist_ok=True)

        memory_config = {
            "vector_store": {
                "provider": "faiss",
                "config": {
                    "collection_name": config.method_name,
                    "path": str(faiss_dir),
                    "embedding_model_dims": config.memory_embedding_dim,
                },
            },
            "llm": {
                "provider": config.memory_llm_provider,
                "config": self._llm_config(config),
            },
            "embedder": {
                "provider": "huggingface",
                "config": self._embedding_config(config),
            },
            "history_db_path": str(memory_dir / "history.db"),
        }
        memory = Memory.from_config(memory_config)
        if config.reset_on_init and hasattr(memory, "reset"):
            memory.reset()
        self._memory_llm_usage_tracker = install_mem0_usage_tracker(getattr(memory, "llm", None))
        return memory

    def _close_memory_runtime(self) -> None:
        if self.memory is not None:
            if hasattr(self.memory, "reset"):
                self.memory.reset()
            if hasattr(self.memory, "close"):
                self.memory.close()
        self.memory = None
        self._source_map = {}
        self._memory_llm_usage_tracker = None

    def _llm_config(self, config: Mem0Config) -> dict[str, Any]:
        llm_config: dict[str, Any] = {
            "api_key": config.memory_llm_api_key,
            "model": config.memory_llm_model,
            "temperature": config.temperature,
        }
        if config.memory_llm_provider == "vllm":
            llm_config["vllm_base_url"] = config.memory_llm_base_url.rstrip("/")
        elif config.memory_llm_provider == "openai":
            llm_config["openai_base_url"] = config.memory_llm_base_url.rstrip("/")
        else:
            llm_config["base_url"] = config.memory_llm_base_url.rstrip("/")
        return llm_config

    def _embedding_config(self, config: Mem0Config) -> dict[str, Any]:
        return {
            "model": config.memory_embedding_model,
            "embedding_dims": config.memory_embedding_dim,
        }

    def _memory_llm_usage(self) -> dict[str, int | float]:
        if self._memory_llm_usage_tracker is None:
            return empty_mem0_usage()
        return self._memory_llm_usage_tracker.snapshot()

    def _user_ids(self, sample_id: str) -> tuple[str, str]:
        return f"{sample_id}::speaker_a", f"{sample_id}::speaker_b"

    def _build_perspective_messages(
        self,
        sample: Sample,
        speaker_a: str,
        speaker_b: str,
    ) -> tuple[list[dict[str, str]], list[dict[str, str]], list[str]]:
        speaker_a_messages: list[dict[str, str]] = []
        speaker_b_messages: list[dict[str, str]] = []
        turn_ids: list[str] = []
        for turn in sample.conversation_turns:
            speaker = str(turn.get("speaker") or "")
            timestamp = str(turn.get("timestamp") or "unknown time")
            content = str(turn.get("content") or "").strip()
            if not speaker or not content:
                continue
            message_content = f"{speaker} at {timestamp}: {content}"
            if speaker == speaker_a:
                speaker_a_messages.append({"role": "user", "content": message_content})
                speaker_b_messages.append({"role": "assistant", "content": message_content})
            elif speaker == speaker_b:
                speaker_a_messages.append({"role": "assistant", "content": message_content})
                speaker_b_messages.append({"role": "user", "content": message_content})
            else:
                raise ValueError(f"Unknown speaker in sample {sample.sample_id or sample.qid}: {speaker}")
            turn_ids.append(str(turn.get("turn_id") or ""))
        return speaker_a_messages, speaker_b_messages, turn_ids

    def _session_batches(
        self,
        sample: Sample,
        messages: list[dict[str, str]],
        turn_ids: list[str],
    ) -> list[tuple[str | None, str | None, list[dict[str, str]], list[str]]]:
        turns_by_session: dict[str | None, list[int]] = defaultdict(list)
        message_index = 0
        for turn in sample.conversation_turns:
            if not str(turn.get("speaker") or "") or not str(turn.get("content") or "").strip():
                continue
            turns_by_session[turn.get("session_id")].append(message_index)
            message_index += 1

        batches: list[tuple[str | None, str | None, list[dict[str, str]], list[str]]] = []
        for session_id, indexes in turns_by_session.items():
            session_messages = [messages[index] for index in indexes]
            session_turn_ids = [turn_ids[index] for index in indexes if index < len(turn_ids)]
            timestamp = None
            for turn in sample.conversation_turns:
                if turn.get("session_id") == session_id:
                    timestamp = turn.get("timestamp")
                    break
            for start in range(0, len(session_messages), self.config.batch_size):
                batch = session_messages[start : start + self.config.batch_size]
                batch_turn_ids = session_turn_ids[start : start + self.config.batch_size]
                if batch:
                    batches.append((session_id, timestamp, batch, batch_turn_ids))
        return batches

    def prepare_sample(self, sample: Sample) -> None:
        self._close_memory_runtime()
        self.memory = self._create_memory_runtime(self.config)

        sample_id = sample.sample_id or sample.qid
        speaker_a = str(sample.metadata.get("speaker_a") or "speaker_a")
        speaker_b = str(sample.metadata.get("speaker_b") or "speaker_b")
        speaker_a_user_id, speaker_b_user_id = self._user_ids(sample_id)
        speaker_a_messages, speaker_b_messages, turn_ids = self._build_perspective_messages(
            sample, speaker_a, speaker_b
        )

        t0 = time.perf_counter()
        add_call_count = 0
        batch_count = 0
        for user_id, speaker, messages in (
            (speaker_a_user_id, speaker_a, speaker_a_messages),
            (speaker_b_user_id, speaker_b, speaker_b_messages),
        ):
            for session_id, timestamp, batch, batch_dia_ids in self._session_batches(sample, messages, turn_ids):
                add_results = self.memory.add(
                    messages=batch,
                    user_id=user_id,
                    metadata={
                        "sample_id": sample_id,
                        "speaker": speaker,
                        "session_id": session_id,
                        "timestamp": timestamp,
                    },
                    infer=self.config.infer,
                )
                for result in self._normalize_add_results(add_results):
                    memory_id = str(result.get("id", "")).strip()
                    if memory_id and batch_dia_ids:
                        self._source_map[memory_id] = [tid for tid in batch_dia_ids if tid]
                add_call_count += 1
                batch_count += 1

        self._current_sample_id = sample_id
        self._current_speaker_a = speaker_a
        self._current_speaker_b = speaker_b
        prepare_ms = (time.perf_counter() - t0) * 1000.0
        self._last_prepare_stats = {
            "prepare_latency_ms": prepare_ms,
            "memory_add_call_count": add_call_count,
            "memory_add_batch_count": batch_count,
            **format_mem0_ingest_stats(self._memory_llm_usage()),
        }

    def _normalize_add_results(self, payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in ("results", "memory", "memories"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [item for item in value if isinstance(item, dict)]
            if payload.get("id") is not None:
                return [payload]
        return []

    def _extract_results(self, search_result: Any) -> list[dict[str, Any]]:
        if isinstance(search_result, dict) and isinstance(search_result.get("results"), list):
            return [item for item in search_result["results"] if isinstance(item, dict)]
        if isinstance(search_result, list):
            return [item for item in search_result if isinstance(item, dict)]
        return []

    def _memory_text(self, item: dict[str, Any]) -> str:
        memory = item.get("memory")
        if isinstance(memory, dict):
            memory = memory.get("text") or memory.get("memory") or memory.get("data")
        if memory is None:
            memory = item.get("text") or item.get("data")
        return str(memory or "")

    def _memory_to_doc(self, item: dict[str, Any], user_id: str, index: int) -> Document:
        memory_id = str(item.get("id") or f"{user_id}:memory:{index}")
        metadata = dict(item.get("metadata") or {})
        metadata.update(
            {
                "source": "mem0",
                "user_id": user_id,
                "hash": item.get("hash"),
                "created_at": item.get("created_at"),
                "updated_at": item.get("updated_at"),
                "source_ids": self._source_map.get(memory_id, []),
            }
        )
        return Document(
            doc_id=memory_id,
            text=self._memory_text(item),
            score=float(item["score"]) if item.get("score") is not None else None,
            title=metadata.get("speaker"),
            metadata=metadata,
        )

    def _format_memories(self, items: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for item in items:
            metadata = item.get("metadata") or {}
            timestamp = metadata.get("timestamp") or item.get("created_at") or ""
            speaker = metadata.get("speaker") or ""
            memory = self._memory_text(item).strip()
            if not memory:
                continue
            if speaker and timestamp:
                lines.append(f"{speaker} at {timestamp}: {memory}")
            elif timestamp:
                lines.append(f"[{timestamp}] {memory}")
            else:
                lines.append(memory)
        return "\n".join(lines)

    def _response_text(self, response: Any) -> str:
        if isinstance(response, str):
            return response
        if isinstance(response, dict) and "content" in response:
            return str(response["content"])
        return str(response)

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        sample_id = str(query.metadata.get("sample_id") or self._current_sample_id or "sample")
        speaker_a = str(query.metadata.get("speaker_a") or self._current_speaker_a or "speaker_a")
        speaker_b = str(query.metadata.get("speaker_b") or self._current_speaker_b or "speaker_b")
        speaker_a_user_id, speaker_b_user_id = self._user_ids(sample_id)

        search_t0 = time.perf_counter()
        speaker_a_t0 = time.perf_counter()
        speaker_a_search = self.memory.search(
            query=query.question,
            filters={"user_id": speaker_a_user_id},
            top_k=self.config.top_k,
        )
        speaker_a_search_ms = (time.perf_counter() - speaker_a_t0) * 1000.0

        speaker_b_t0 = time.perf_counter()
        speaker_b_search = self.memory.search(
            query=query.question,
            filters={"user_id": speaker_b_user_id},
            top_k=self.config.top_k,
        )
        speaker_b_search_ms = (time.perf_counter() - speaker_b_t0) * 1000.0
        search_ms = (time.perf_counter() - search_t0) * 1000.0

        speaker_a_results = self._extract_results(speaker_a_search)
        speaker_b_results = self._extract_results(speaker_b_search)
        retrieved_docs = [
            self._memory_to_doc(item, speaker_a_user_id, index)
            for index, item in enumerate(speaker_a_results)
        ] + [
            self._memory_to_doc(item, speaker_b_user_id, index)
            for index, item in enumerate(speaker_b_results)
        ]

        prompt = self.config.prompt_template.format(
            speaker_a=speaker_a,
            speaker_b=speaker_b,
            speaker_a_memories=self._format_memories(speaker_a_results),
            speaker_b_memories=self._format_memories(speaker_b_results),
            question=query.question,
        )

        llm_t0 = time.perf_counter()
        response = self.answer_llm.complete(
            prompt,
            max_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        llm_ms = (time.perf_counter() - llm_t0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        trace = Trace(
            retrieved_docs=retrieved_docs,
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "llm_latency_ms": llm_ms,
                "memory_search_latency_ms": search_ms,
                "speaker_a_search_latency_ms": speaker_a_search_ms,
                "speaker_b_search_latency_ms": speaker_b_search_ms,
                "n_speaker_a_memories": len(speaker_a_results),
                "n_speaker_b_memories": len(speaker_b_results),
                "speaker_a_user_id": speaker_a_user_id,
                "speaker_b_user_id": speaker_b_user_id,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=self._response_text(response.text)), trace
