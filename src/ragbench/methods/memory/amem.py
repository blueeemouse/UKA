from __future__ import annotations

import sys
import time
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


DEFAULT_ANSWER_PROMPT = """Based on the context: {memories}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.
Question: {question}
Short answer:"""


@dataclass
class AMemConfig:
    memory_dir: str
    source_path: str = "third_party/a-mem"
    method_name: str = "amem"
    top_k: int = 10
    retriever_type: str = "dense"
    memory_llm_backend: str = "openai"
    memory_llm_model: str = "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
    memory_llm_api_key: str = "EMPTY"
    memory_llm_base_url: str = "http://localhost:8000/v1"
    memory_llm_temperature: float = 0.7
    memory_llm_max_tokens: int = 2000
    memory_embedding_model: str = "/raid5/zhiyangli/model/all-MiniLM-L6-v2"
    answer_max_tokens: int = 128
    temperature: float = 0.0
    prompt_template: str = DEFAULT_ANSWER_PROMPT
    reset_on_init: bool = True
    expand_linked_neighbors: bool = False
    max_linked_neighbors_per_root: int | None = None
    suppress_amem_stdout: bool = True


class _OpenAICompatibleJSONController:
    """Small adapter matching A-MEM's LLM controller interface for local vLLM."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        temperature: float,
        max_tokens: int,
    ):
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url.rstrip("/"))
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def get_completion(
        self,
        prompt: str,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.7,
    ) -> str:
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You must respond with a JSON object."},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature if self.temperature is not None else temperature,
            "max_tokens": self.max_tokens,
        }
        if response_format:
            request_kwargs["response_format"] = response_format
        try:
            response = self.client.chat.completions.create(**request_kwargs)
        except Exception:
            if response_format:
                request_kwargs.pop("response_format", None)
                response = self.client.chat.completions.create(**request_kwargs)
            else:
                raise
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        return response.choices[0].message.content or "{}"


class AMemMemoryMethod(RAGMethod):
    name = "amem"
    requires_corpus_index = False

    def __init__(self, config: AMemConfig, answer_llm: LLMClient):
        self.config = config
        self.answer_llm = answer_llm
        self.memory_system = None
        self._memory_layer_module = None
        self._current_sample_id: str | None = None
        self._note_source_map: dict[str, list[str]] = {}
        self._last_prepare_stats: dict[str, Any] = {}

    def _import_memory_layer(self):
        if self._memory_layer_module is not None:
            return self._memory_layer_module

        source_path = Path(self.config.source_path)
        if not source_path.is_absolute():
            cwd_candidate = Path.cwd() / source_path
            repo_candidate = Path(__file__).resolve().parents[4] / source_path
            source_path = cwd_candidate if cwd_candidate.exists() else repo_candidate
        if not source_path.exists():
            raise FileNotFoundError(f"A-MEM source_path does not exist: {source_path}")
        source_path_str = str(source_path.resolve())
        if source_path_str not in sys.path:
            sys.path.insert(0, source_path_str)

        import memory_layer  # type: ignore[import-not-found]

        self._memory_layer_module = memory_layer
        return memory_layer

    def _create_memory_system(self):
        if self.config.retriever_type != "dense":
            raise ValueError("A-MEM first implementation supports only retriever_type='dense'.")

        memory_layer = self._import_memory_layer()
        memory_system = memory_layer.AgenticMemorySystem(
            model_name=self.config.memory_embedding_model,
            llm_backend=self.config.memory_llm_backend,
            llm_model=self.config.memory_llm_model,
            api_key=self.config.memory_llm_api_key,
            api_base=self.config.memory_llm_base_url,
        )
        if self.config.memory_llm_backend == "openai" and self.config.memory_llm_base_url:
            memory_system.llm_controller.llm = _OpenAICompatibleJSONController(
                model=self.config.memory_llm_model,
                api_key=self.config.memory_llm_api_key,
                base_url=self.config.memory_llm_base_url,
                temperature=self.config.memory_llm_temperature,
                max_tokens=self.config.memory_llm_max_tokens,
            )
        return memory_system

    def _source_ids_for_turn(self, sample: Sample, turn: dict[str, Any], turn_index: int) -> list[str]:
        dataset = str(sample.metadata.get("dataset") or "")
        session_id = str(turn.get("session_id") or "session")
        turn_id = str(turn.get("turn_id") or f"{session_id}:{turn_index}")
        metadata = turn.get("metadata") if isinstance(turn.get("metadata"), dict) else {}

        source_ids = []
        for key in ("source_ids", "supporting_doc_ids", "evidence"):
            value = metadata.get(key) or turn.get(key)
            if isinstance(value, list):
                source_ids.extend(str(item) for item in value)
            elif value:
                source_ids.append(str(value))

        if dataset == "longmemeval":
            # LongMemEval recall is session-level; answer_session_ids are the gold labels.
            source_ids.append(session_id)
        elif dataset == "locomo":
            source_ids.append(turn_id)
        else:
            source_ids.append(turn_id)

        deduped = []
        seen = set()
        for source_id in source_ids:
            if source_id not in seen:
                deduped.append(source_id)
                seen.add(source_id)
        return deduped

    def _format_turn_for_memory(self, turn: dict[str, Any], source_ids: list[str]) -> str:
        speaker = str(turn.get("speaker") or turn.get("role") or "Unknown")
        timestamp = str(turn.get("timestamp") or "unknown time")
        content = str(turn.get("content") or "").strip()
        source_marker = ",".join(source_ids)
        return f"[source_ids: {source_marker}] {speaker} at {timestamp}: {content}"

    def prepare_sample(self, sample: Sample) -> None:
        t0 = time.perf_counter()
        self.memory_system = self._create_memory_system()
        self._note_source_map = {}
        self._current_sample_id = sample.sample_id or sample.qid

        add_count = 0
        from tqdm import tqdm

        turns = list(enumerate(sample.conversation_turns))
        for turn_index, turn in tqdm(
            turns,
            desc=f"Ingest {self._current_sample_id}",
            unit="turn",
            leave=False,
        ):
            content = str(turn.get("content") or "").strip()
            if not content:
                continue
            source_ids = self._source_ids_for_turn(sample, turn, turn_index)
            memory_text = self._format_turn_for_memory(turn, source_ids)
            output_buffer = StringIO()
            stdout_context = redirect_stdout(output_buffer) if self.config.suppress_amem_stdout else nullcontext()
            stderr_context = redirect_stderr(output_buffer) if self.config.suppress_amem_stdout else nullcontext()
            with stdout_context, stderr_context:
                note_id = self.memory_system.add_note(
                    memory_text,
                    time=str(turn.get("timestamp") or ""),
                )
            self._note_source_map[str(note_id)] = source_ids
            add_count += 1

        prepare_ms = (time.perf_counter() - t0) * 1000.0
        memory_llm = getattr(getattr(self.memory_system, "llm_controller", None), "llm", None)
        memory_prompt_tokens = int(getattr(memory_llm, "prompt_tokens", 0) or 0)
        memory_completion_tokens = int(getattr(memory_llm, "completion_tokens", 0) or 0)
        self._last_prepare_stats = {
            "prepare_latency_ms": prepare_ms,
            "memory_add_count": add_count,
            "n_memories": self._memory_count(),
            "prepare_token_usage_available": True,
            "memory_llm_prompt_tokens": memory_prompt_tokens,
            "memory_llm_completion_tokens": memory_completion_tokens,
            "memory_llm_total_tokens": memory_prompt_tokens + memory_completion_tokens,
        }

    def _memory_count(self) -> int:
        memories = getattr(self.memory_system, "memories", None)
        return len(memories) if isinstance(memories, dict) else 0

    def _all_memories(self) -> list[Any]:
        memories = getattr(self.memory_system, "memories", None)
        if isinstance(memories, dict):
            return list(memories.values())
        return []

    def _memory_by_id(self) -> dict[str, Any]:
        memories = getattr(self.memory_system, "memories", None)
        if not isinstance(memories, dict):
            return {}
        return {str(key): value for key, value in memories.items()}

    def _format_memory_note(self, memory: Any) -> str:
        parts = [str(getattr(memory, "content", "") or "").strip()]
        context = str(getattr(memory, "context", "") or "").strip()
        if context:
            parts.append(f"Context: {context}")
        keywords = getattr(memory, "keywords", None) or []
        if keywords:
            parts.append("Keywords: " + ", ".join(str(item) for item in keywords))
        tags = getattr(memory, "tags", None) or []
        if tags:
            parts.append("Tags: " + ", ".join(str(item) for item in tags))
        return "\n".join(part for part in parts if part)

    def _source_ids_for_memory(self, memory: Any) -> list[str]:
        note_id = str(getattr(memory, "id", "") or "")
        if note_id and note_id in self._note_source_map:
            return list(self._note_source_map[note_id])
        return []

    def _retrieve_context(self, question: str) -> tuple[list[Any], list[Any], list[Document], str, list[list[str]], float]:
        if self.memory_system is None:
            raise RuntimeError("A-MEM method is not prepared. Call prepare_sample first.")

        search_t0 = time.perf_counter()
        all_memories = self._all_memories()
        memories_by_id = self._memory_by_id()
        if not all_memories:
            return [], [], [], "", [], (time.perf_counter() - search_t0) * 1000.0

        indices = self.memory_system.retriever.search(question, self.config.top_k)
        root_memories = []
        context_memories = []
        seen_note_ids = set()

        def add_memory(memory: Any) -> None:
            note_id = str(getattr(memory, "id", id(memory)))
            if note_id in seen_note_ids:
                return
            context_memories.append(memory)
            seen_note_ids.add(note_id)

        for index in indices:
            if index < 0 or index >= len(all_memories):
                continue
            root_memory = all_memories[index]
            root_memories.append(root_memory)
            add_memory(root_memory)

            if not self.config.expand_linked_neighbors:
                continue

            linked_count = 0
            for neighbor in getattr(root_memory, "links", None) or []:
                if self.config.max_linked_neighbors_per_root is not None:
                    if linked_count >= self.config.max_linked_neighbors_per_root:
                        break
                neighbor_memory = None
                if isinstance(neighbor, int):
                    if 0 <= neighbor < len(all_memories):
                        neighbor_memory = all_memories[neighbor]
                else:
                    neighbor_memory = memories_by_id.get(str(neighbor))
                if neighbor_memory is not None:
                    add_memory(neighbor_memory)
                    linked_count += 1

        docs = []
        source_id_groups = []
        for index, memory in enumerate(context_memories):
            source_ids = self._source_ids_for_memory(memory)
            if source_ids:
                source_id_groups.append(source_ids)
            note_id = str(getattr(memory, "id", f"amem:{index}"))
            docs.append(
                Document(
                    doc_id=note_id,
                    text=self._format_memory_note(memory),
                    title="amem_memory_note",
                    score=None,
                    metadata={
                        "source": "amem",
                        "sample_id": self._current_sample_id,
                        "source_ids": source_ids,
                        "is_root_retrieval": memory in root_memories,
                        "links": list(getattr(memory, "links", None) or []),
                    },
                )
            )

        context = "\n\n".join(f"[{index + 1}]\n{doc.text}" for index, doc in enumerate(docs))
        search_ms = (time.perf_counter() - search_t0) * 1000.0
        return root_memories, context_memories, docs, context, source_id_groups, search_ms

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        root_memories, context_memories, docs, context, source_id_groups, search_ms = self._retrieve_context(
            query.question
        )
        prompt = self.config.prompt_template.format(
            memories=context or "No retrieved memories found.",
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
            retrieved_docs=docs,
            reasoning_steps=[
                f"A-MEM dense root search returned {len(root_memories)} notes",
                f"A-MEM context contains {len(context_memories)} notes",
            ],
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "retriever_type": self.config.retriever_type,
                "expand_linked_neighbors": self.config.expand_linked_neighbors,
                "n_retrieved": len(root_memories),
                "n_context_memories": len(context_memories),
                "retrieved_source_id_groups": source_id_groups,
                "search_latency_ms": search_ms,
                "llm_latency_ms": llm_ms,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=response.text.strip()), trace
