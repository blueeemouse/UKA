from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import httpx

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


DEFAULT_ANSWER_PROMPT = """You are an intelligent memory assistant tasked with retrieving accurate information from the provided conversation memories.

# CONTEXT:
{memories}

# INSTRUCTIONS:
1. Analyze the context carefully.
2. Focus on explicit facts, dates, events, and entities.
3. Pay attention to timestamps if present.
4. Use only information from the context; do not guess.
5. Provide a concise answer: 5 words or less.
6. If unsure, respond "unknown".

# QUESTION:
{question}

# ANSWER:"""

WORKFLOW_DECISION_PROMPT = """You are an intelligent conversation agent.

Your goal: Decide whether answering this question requires:
1. searching the archival memory,
2. searching the recall memory, or
3. answering directly from your knowledge.

Question: {question}

# RULES:
- Prefer recall memory if the fact may have been previously stored during this QA process.
- Use archival memory if it involves events or conversations in the dataset.
- Answer directly only if no memory is needed.
- Respond with ONE of: search_archival / search_recall / direct"""

WORKFLOW_CURATOR_PROMPT = """You are a memory curator.

# INPUT:
Q: {question}
A: {answer}

# RULES TO WRITE RECALL MEMORY:
1. Extract ONE clear, important fact from the QA.
2. Only store timestamped events, facts, or entities useful for future conversations.
3. Ignore trivial conversational text.
4. Format as a single concise sentence.
5. If no important fact is present, output NONE.

# OUTPUT:"""


@dataclass
class MemGPTLettaConfig:
    letta_base_url: str = "http://127.0.0.1:8283"
    letta_token: str | None = None
    method_name: str = "memgpt_letta"
    run_id: str | None = None
    top_k: int = 10
    answer_mode: str = "agent_loop"
    agent_type: str = "memgpt_agent"
    max_steps: int = 10
    delete_agent_on_finish: bool = True
    request_timeout_s: float = 120.0
    answer_max_tokens: int = 128
    temperature: float = 0.0
    tool_return_max_chars: int = 2000
    max_archival_tokens: int = 8192
    # Memory-in waits briefly after all archival inserts so the embedding index
    # is searchable before the first QA. Keep the generic default at zero to
    # preserve existing retrieval_prompt behavior; workflow configs opt in.
    archival_insert_sleep_s: float = 0.0
    prompt_template: str = DEFAULT_ANSWER_PROMPT
    workflow_recall_enabled: bool = True
    workflow_fallback_enabled: bool = True
    workflow_curator_enabled: bool = True
    agent_name_prefix: str = "memgpt_letta"
    memory_llm_model: str = "Qwen/Qwen2.5-72B-Instruct-AWQ"
    memory_llm_base_url: str = "http://localhost:8000/v1"
    memory_llm_endpoint_type: str = "openai"
    memory_llm_context_window: int = 32768
    memory_embedding_model: str = "all-MiniLM-L6-v2"
    memory_embedding_base_url: str = "http://localhost:7999/v1"
    memory_embedding_endpoint_type: str = "openai"
    memory_embedding_dim: int = 384


class MemGPTLettaMemoryMethod(RAGMethod):
    name = "memgpt_letta"
    requires_corpus_index = False

    def __init__(self, config: MemGPTLettaConfig, answer_llm: LLMClient):
        self.config = config
        self.answer_llm = answer_llm
        self.client = httpx.Client(
            base_url=self._base_url(config.letta_base_url),
            timeout=config.request_timeout_s,
            headers=self._headers(config),
        )
        self._current_sample_id: str | None = None
        self._current_agent_id: str | None = None
        self._current_agent_name: str | None = None
        self._last_prepare_stats: dict[str, Any] = {}
        self._current_recall_memories: list[str] = []
        self._session_turn_ids_map: dict[str, list[str]] = {}

    def _base_url(self, url: str) -> str:
        return str(url or "").rstrip("/")

    def _headers(self, config: MemGPTLettaConfig) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if config.letta_token:
            headers["Authorization"] = f"Bearer {config.letta_token}"
        return headers

    def _safe_name(self, value: Any) -> str:
        normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value))
        return normalized.strip("_") or "sample"

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self.client.request(method, path, **kwargs)
        response.raise_for_status()
        if response.content:
            return response.json()
        return None

    def _create_agent(self, sample_id: str) -> tuple[str, str]:
        run_part = self._safe_name(self.config.run_id or "run")
        sample_part = self._safe_name(sample_id)
        agent_name = f"{self.config.agent_name_prefix}_{run_part}_{sample_part}"[:240]
        payload = {
            "name": agent_name,
            "agent_type": self.config.agent_type,
            "include_base_tools": True,
            "llm_config": {
                "model": self.config.memory_llm_model,
                "model_endpoint": self._base_url(self.config.memory_llm_base_url),
                "model_endpoint_type": self.config.memory_llm_endpoint_type,
                "context_window": self.config.memory_llm_context_window,
            },
            "embedding_config": {
                "embedding_model": self.config.memory_embedding_model,
                "embedding_endpoint": self._base_url(self.config.memory_embedding_base_url),
                "embedding_endpoint_type": self.config.memory_embedding_endpoint_type,
                "embedding_dim": self.config.memory_embedding_dim,
            },
        }
        data = self._request("POST", "/v1/agents/", json=payload)
        agent_id = str(data.get("id") if isinstance(data, dict) else "")
        if not agent_id:
            raise RuntimeError(f"Letta did not return an agent id: {data}")
        return agent_id, agent_name

    def _message_text(self, message: dict[str, Any]) -> str:
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("content")
                    if text:
                        parts.append(str(text))
            return "\n".join(parts)
        return str(message.get("message") or "")

    def _extract_agent_answer(self, response: dict[str, Any]) -> str:
        messages = response.get("messages") if isinstance(response, dict) else []
        if not isinstance(messages, list):
            return ""

        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            if message.get("message_type") == "assistant_message":
                text = self._message_text(message).strip()
                if text:
                    return text

        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            if message.get("message_type") != "tool_call_message":
                continue
            tool_call = message.get("tool_call") or {}
            if not isinstance(tool_call, dict) or tool_call.get("name") != "send_message":
                continue
            arguments = tool_call.get("arguments")
            if isinstance(arguments, str):
                try:
                    import json

                    arguments = json.loads(arguments)
                except Exception:
                    return arguments.strip()
            if isinstance(arguments, dict):
                return str(arguments.get("message") or "").strip()
        return ""

    def _truncate(self, value: Any, max_chars: int | None = None) -> str:
        text = str(value or "")
        limit = max_chars if max_chars is not None else self.config.tool_return_max_chars
        if limit <= 0 or len(text) <= limit:
            return text
        return text[:limit] + f"... [truncated {len(text) - limit} chars]"

    def _compact_tool_call(self, message: dict[str, Any]) -> dict[str, Any]:
        tool_call = message.get("tool_call") if isinstance(message.get("tool_call"), dict) else {}
        return {
            "message_type": message.get("message_type"),
            "date": message.get("date"),
            "step_id": message.get("step_id"),
            "tool_call_id": tool_call.get("tool_call_id"),
            "name": tool_call.get("name"),
            "arguments": self._truncate(tool_call.get("arguments"), self.config.tool_return_max_chars),
        }

    def _compact_tool_return(self, message: dict[str, Any]) -> dict[str, Any]:
        return {
            "message_type": message.get("message_type"),
            "date": message.get("date"),
            "step_id": message.get("step_id"),
            "tool_call_id": message.get("tool_call_id"),
            "status": message.get("status"),
            "tool_return": self._truncate(message.get("tool_return"), self.config.tool_return_max_chars),
        }

    def _session_memories(self, sample: Sample) -> list[tuple[str | None, str | None, str]]:
        turns_by_session: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
        for turn in sample.conversation_turns:
            content = str(turn.get("content") or "").strip()
            speaker = str(turn.get("speaker") or "").strip()
            if not content or not speaker:
                continue
            turns_by_session[turn.get("session_id")].append(turn)

        memories = []
        for session_id, turns in turns_by_session.items():
            timestamp = None
            lines = []
            for turn in turns:
                timestamp = timestamp or turn.get("timestamp")
                speaker = str(turn.get("speaker") or "Unknown")
                content = str(turn.get("content") or "").strip()
                lines.append(f"{speaker}: {content}")
            if lines:
                header = f"--- Session Date: {timestamp or 'unknown time'} ---"
                memories.append((session_id, timestamp, "\n".join([header, *lines])))
        return memories

    @staticmethod
    def _approx_token_count(text: str) -> int:
        """Match Letta's ApproxTokenCounter: ceil(utf8_bytes / 4)."""
        return (len(text.encode("utf-8")) + 3) // 4

    def prepare_sample(self, sample: Sample) -> None:
        sample_id = sample.sample_id or sample.qid
        t0 = time.perf_counter()
        agent_id, agent_name = self._create_agent(sample_id)

        session_turn_ids: dict[str, list[str]] = defaultdict(list)
        for turn in sample.conversation_turns:
            sid = str(turn.get("session_id") or "")
            tid = str(turn.get("turn_id") or "")
            if sid and tid:
                session_turn_ids[sid].append(tid)
        self._session_turn_ids_map = dict(session_turn_ids)

        insert_count = 0
        truncation_warnings = []
        insert_t0 = time.perf_counter()
        for session_id, timestamp, memory_text in self._session_memories(sample):
            tags = [self.config.method_name, str(sample_id)]
            if self.config.run_id:
                tags.append(str(self.config.run_id))
            if session_id is not None:
                tags.append(str(session_id))
            # Letta archival_memory_token_limit = 8192 (letta/settings.py:463)
            # Uses ApproxTokenCounter: ceil(utf8_bytes / 4) (letta/services/context_window_calculator/token_counter.py:87)
            # Letta rejects with 400 if exceeded; we pre-truncate to avoid round-trip
            max_tokens = self.config.max_archival_tokens
            actual_tokens = self._approx_token_count(memory_text)
            if actual_tokens > max_tokens:
                truncation_warnings.append(
                    f"session {session_id}: {actual_tokens} tokens > {max_tokens} limit, truncating"
                )
                target_bytes = max_tokens * 4
                encoded = memory_text.encode("utf-8")
                if len(encoded) > target_bytes:
                    truncated = encoded[:target_bytes]
                    memory_text = truncated.decode("utf-8", errors="ignore")
            payload: dict[str, Any] = {"text": memory_text, "tags": tags}
            self._request("POST", f"/v1/agents/{agent_id}/archival-memory", json=payload)
            insert_count += 1

        if self.config.archival_insert_sleep_s > 0:
            time.sleep(self.config.archival_insert_sleep_s)

        insert_ms = (time.perf_counter() - insert_t0) * 1000.0
        prepare_ms = (time.perf_counter() - t0) * 1000.0

        self._current_sample_id = sample_id
        self._current_agent_id = agent_id
        self._current_agent_name = agent_name
        self._current_recall_memories = []
        self._last_prepare_stats = {
            "prepare_latency_ms": prepare_ms,
            "archival_insert_call_count": insert_count,
            "archival_insert_latency_ms": insert_ms,
            "prepare_token_usage_available": False,
            "archival_truncation_warnings": truncation_warnings,
        }

    def cleanup_sample(self, sample: Sample) -> None:
        if not self.config.delete_agent_on_finish or not self._current_agent_id:
            return
        self._request("DELETE", f"/v1/agents/{self._current_agent_id}")
        self._current_agent_id = None
        self._current_agent_name = None
        self._current_recall_memories = []
        self._session_turn_ids_map = {}

    def _search_passages(self, question: str) -> tuple[list[dict[str, Any]], float]:
        if not self._current_agent_id:
            raise RuntimeError("Letta agent is not prepared. Call prepare_sample first.")
        t0 = time.perf_counter()
        data = self._request(
            "POST",
            "/v1/passages/search",
            json={
                "query": question,
                "agent_id": self._current_agent_id,
                "limit": self.config.top_k,
            },
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)], latency_ms
        return [], latency_ms

    def _result_to_doc(self, result: dict[str, Any]) -> Document:
        passage = result.get("passage") if isinstance(result.get("passage"), dict) else {}
        metadata = dict(passage.get("metadata") or {})
        tags = passage.get("tags") or []
        source_ids: list[str] = []
        for tag in tags:
            tag_str = str(tag)
            if tag_str in self._session_turn_ids_map:
                source_ids = self._session_turn_ids_map[tag_str]
                break
        metadata.update(
            {
                "source": "letta",
                "agent_id": self._current_agent_id,
                "agent_name": self._current_agent_name,
                "created_at": passage.get("created_at"),
                "tags": tags,
                "search_metadata": result.get("metadata") or {},
                "source_ids": source_ids,
            }
        )
        score = result.get("score")
        return Document(
            doc_id=str(passage.get("id") or "letta-passage"),
            text=str(passage.get("text") or ""),
            title="archival_memory",
            score=float(score) if score is not None else None,
            metadata=metadata,
        )

    def _format_memories(self, docs: list[Document]) -> str:
        lines = []
        for index, doc in enumerate(docs, start=1):
            timestamp = doc.metadata.get("created_at") or "unknown time"
            score = f", score={doc.score:.4f}" if doc.score is not None else ""
            lines.append(f"[{index}] ({timestamp}{score})\n{doc.text}")
        return "\n\n".join(lines) if lines else "No specific memory found."

    @staticmethod
    def _workflow_memory_text(docs: list[Document]) -> str:
        """Match Memory-in: answer from passage text, not retrieval metadata."""
        texts = [doc.text for doc in docs if doc.text]
        return "\n\n".join(texts) if texts else "No specific memory found."

    @staticmethod
    def _first_sentence(text: str) -> str:
        """Match Memory-in's concise-answer post-processing."""
        normalized = re.sub(r"^(Answer|A):\s*", "", str(text or "").strip(), flags=re.IGNORECASE)
        return re.split(r"[。.!?\n]", normalized, maxsplit=1)[0].strip()

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self.config.answer_mode == "agent_loop":
            return self._answer_with_agent_loop(query)
        if self.config.answer_mode == "workflow":
            return self._answer_with_workflow(query)
        if self.config.answer_mode != "retrieval_prompt":
            raise ValueError(f"Unsupported Letta answer_mode: {self.config.answer_mode}")
        return self._answer_with_retrieval_prompt(query)

    def _answer_with_agent_loop(self, query: Query) -> tuple[Answer, Trace]:
        if not self._current_agent_id:
            raise RuntimeError("Letta agent is not prepared. Call prepare_sample first.")

        t0 = time.perf_counter()
        payload = {
            "messages": [{"role": "user", "content": query.question}],
            "max_steps": self.config.max_steps,
            "streaming": False,
            "use_assistant_message": True,
        }
        response = self._request("POST", f"/v1/agents/{self._current_agent_id}/messages", json=payload)
        total_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(response, dict):
            response = {}

        messages = response.get("messages") if isinstance(response.get("messages"), list) else []
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        text = self._extract_agent_answer(response)
        tool_calls = [
            self._compact_tool_call(message)
            for message in messages
            if isinstance(message, dict) and message.get("message_type") == "tool_call_message"
        ]
        tool_returns = [
            self._compact_tool_return(message)
            for message in messages
            if isinstance(message, dict) and message.get("message_type") == "tool_return_message"
        ]
        reasoning_steps = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("message_type") == "reasoning_message":
                reasoning_steps.append(self._truncate(message.get("reasoning"), self.config.tool_return_max_chars))

        trace = Trace(
            retrieved_docs=[],
            reasoning_steps=reasoning_steps,
            tool_calls=tool_calls,
            prompt=query.question,
            raw_completion=text,
            token_usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage.get("total_tokens", 0) or 0),
                "step_count": int(usage.get("step_count", 0) or 0),
            },
            latency_ms=total_ms,
            extra={
                "letta_base_url": self._base_url(self.config.letta_base_url),
                "agent_id": self._current_agent_id,
                "agent_name": self._current_agent_name,
                "agent_type": self.config.agent_type,
                "answer_mode": self.config.answer_mode,
                "max_steps": self.config.max_steps,
                "delete_agent_on_finish": self.config.delete_agent_on_finish,
                "stop_reason": response.get("stop_reason"),
                "message_types": [message.get("message_type") for message in messages if isinstance(message, dict)],
                "agent_loop_message_count": len(messages),
                "tool_returns": tool_returns,
                "usage": usage,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=text.strip()), trace

    def _answer_with_retrieval_prompt(self, query: Query) -> tuple[Answer, Trace]:
        t0 = time.perf_counter()
        results, search_ms = self._search_passages(query.question)
        retrieved_docs = [self._result_to_doc(result) for result in results]
        prompt = self.config.prompt_template.format(
            memories=self._format_memories(retrieved_docs),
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
            reasoning_steps=[f"Searched Letta archival passages for agent {self._current_agent_id}"],
            prompt=prompt,
            raw_completion=response.text,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            },
            latency_ms=total_ms,
            extra={
                "letta_base_url": self._base_url(self.config.letta_base_url),
                "agent_id": self._current_agent_id,
                "agent_name": self._current_agent_name,
                "delete_agent_on_finish": self.config.delete_agent_on_finish,
                "archival_search_latency_ms": search_ms,
                "n_archival_memories": len(retrieved_docs),
                "answer_llm_latency_ms": llm_ms,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=response.text.strip()), trace

    def _call_llm(self, prompt: str, max_tokens: int = 128) -> tuple[str, dict[str, int], float]:
        t0 = time.perf_counter()
        response = self.answer_llm.complete(prompt, max_tokens=max_tokens, temperature=self.config.temperature)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return response.text.strip(), {"prompt": response.prompt_tokens, "completion": response.completion_tokens}, latency_ms

    def _workflow_decision(self, question: str) -> tuple[str, dict[str, int], float]:
        prompt = WORKFLOW_DECISION_PROMPT.format(question=question)
        text, tokens, latency = self._call_llm(prompt, max_tokens=16)
        if "search_archival" in text.lower():
            return "search_archival", tokens, latency
        if "search_recall" in text.lower():
            return "search_recall", tokens, latency
        return "direct", tokens, latency

    def _workflow_search_recall(self, question: str) -> tuple[list[Document], float]:
        t0 = time.perf_counter()
        if not self._current_recall_memories:
            return [], (time.perf_counter() - t0) * 1000.0
        keywords = [w.lower() for w in re.findall(r"\w+", question) if len(w) > 2]
        matched: list[str] = []
        for memory in self._current_recall_memories:
            lowered = memory.lower()
            if any(kw in lowered for kw in keywords):
                matched.append(memory)
                if len(matched) >= self.config.top_k:
                    break
        latency_ms = (time.perf_counter() - t0) * 1000.0
        docs = [
            Document(
                doc_id=f"recall-{i}",
                text=text,
                title="recall_memory",
                score=None,
                metadata={"source": "letta_recall"},
            )
            for i, text in enumerate(matched)
        ]
        return docs, latency_ms

    def _is_bad_answer(self, answer: str) -> bool:
        if not answer:
            return True
        lowered = answer.lower()
        bad = ["i don't know", "not sure", "unknown", "no information", "none"]
        return any(b in lowered for b in bad)

    def _workflow_curator(self, question: str, answer: str) -> tuple[str, dict[str, int], float]:
        if not self.config.workflow_curator_enabled:
            return "", {}, 0.0
        prompt = WORKFLOW_CURATOR_PROMPT.format(question=question, answer=answer)
        text, tokens, latency = self._call_llm(prompt, max_tokens=64)
        if text and "none" not in text.lower() and len(text) < 200:
            self._current_recall_memories.append(text)
        return text, tokens, latency

    def _answer_with_workflow(self, query: Query) -> tuple[Answer, Trace]:
        t_start = time.perf_counter()
        accumulated_tokens: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

        def add_tokens(tok: dict[str, int]) -> None:
            accumulated_tokens["prompt_tokens"] += tok.get("prompt", 0)
            accumulated_tokens["completion_tokens"] += tok.get("completion", 0)

        # 1. Decision
        decision, decision_tokens, decision_latency = self._workflow_decision(query.question)
        add_tokens(decision_tokens)

        # 2. Search
        retrieved_docs: list[Document] = []
        search_source = decision
        search_latency = 0.0
        if decision == "search_archival":
            results, search_latency = self._search_passages(query.question)
            retrieved_docs = [self._result_to_doc(r) for r in results]
        elif decision == "search_recall" and self.config.workflow_recall_enabled:
            retrieved_docs, search_latency = self._workflow_search_recall(query.question)
        elif decision == "search_recall":
            search_source = "recall_disabled"

        # 3. Answer — uses same prompt for archival and recall (like memory-in)
        answer_prompt = self.config.prompt_template.format(
            memories=self._workflow_memory_text(retrieved_docs),
            question=query.question,
        )
        answer_text, answer_tokens, answer_latency = self._call_llm(answer_prompt, max_tokens=self.config.answer_max_tokens)
        add_tokens(answer_tokens)

        # 4. Fallback
        fallback_triggered = False
        fallback_latency = 0.0
        bad_answer = self._is_bad_answer(answer_text)
        if bad_answer and self.config.workflow_fallback_enabled and decision != "search_archival":
            fallback_triggered = True
            results, fl = self._search_passages(query.question)
            retrieved_docs = [self._result_to_doc(r) for r in results]
            search_latency += fl
            fallback_prompt = self.config.prompt_template.format(
                memories=self._workflow_memory_text(retrieved_docs),
                question=query.question,
            )
            answer_text, ftok, al = self._call_llm(fallback_prompt, max_tokens=self.config.answer_max_tokens)
            add_tokens(ftok)
            fallback_latency = fl + al

        # 5. Curator
        curator_text, curator_tokens, curator_latency = self._workflow_curator(query.question, answer_text)
        add_tokens(curator_tokens)
        output_text = self._first_sentence(answer_text)

        total_latency = (time.perf_counter() - t_start) * 1000.0
        total_tok = accumulated_tokens["prompt_tokens"] + accumulated_tokens["completion_tokens"]

        trace = Trace(
            retrieved_docs=retrieved_docs,
            reasoning_steps=[
                f"decision: {decision}",
                f"search: {search_source} ({len(retrieved_docs)} results)",
                f"fallback: {fallback_triggered}",
                f"curator: {curator_text[:60] if curator_text else 'none'}",
            ],
            tool_calls=[],
            prompt=answer_prompt,
            raw_completion=answer_text,
            token_usage={
                "prompt_tokens": accumulated_tokens["prompt_tokens"],
                "completion_tokens": accumulated_tokens["completion_tokens"],
                "total_tokens": total_tok,
            },
            latency_ms=total_latency,
            extra={
                "answer_mode": "workflow",
                "decision": decision,
                "fallback_triggered": fallback_triggered,
                "bad_answer_detected": bad_answer,
                "curator_output": curator_text,
                "decision_latency_ms": decision_latency,
                "answer_llm_latency_ms": answer_latency,
                "search_latency_ms": search_latency,
                "fallback_latency_ms": fallback_latency,
                "curator_latency_ms": curator_latency,
                "letta_base_url": self._base_url(self.config.letta_base_url),
                "agent_id": self._current_agent_id,
                "agent_name": self._current_agent_name,
                "delete_agent_on_finish": self.config.delete_agent_on_finish,
                **self._last_prepare_stats,
            },
        )
        return Answer(text=output_text), trace
