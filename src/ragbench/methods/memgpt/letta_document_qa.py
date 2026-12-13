"""MemGPT agent-loop adapter for per-question reference-document QA.

The conversation Letta adapter remains untouched.  This variant uses one
sample-local Letta agent and stores each non-empty source document as one
archival passage, preserving source provenance without inventing speakers or
conversation sessions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

from ...core.types import Answer, Document, Sample, Trace
from ragbench.methods.memory.document_qa import DOCUMENT_QA_SYSTEM_PROMPT, format_document_qa_context
from ragbench.methods.memgpt.letta import MEMGPT_PAPER_MODES, MemGPTLettaConfig, MemGPTLettaMemoryMethod

DOCUMENT_QA_ANSWER_PROMPT = """Context:
{memories}

Question: {question}
Answer:"""



@dataclass
class LettaDocumentQAConfig(MemGPTLettaConfig):
    """Letta Document-QA settings; conversation defaults remain unchanged."""

    method_name: str = "letta_docqa"
    top_k: int = 5
    answer_mode: str = "agent_loop"
    answer_prompt: str = DOCUMENT_QA_ANSWER_PROMPT
    answer_system_prompt: str = DOCUMENT_QA_SYSTEM_PROMPT
    # Conversation-oriented Letta preserves the historical first-sentence
    # post-processing. Long-form document-QA profiles can explicitly disable
    # it without changing existing benchmarks.
    answer_postprocess: str = "first_sentence"
    max_archival_tokens: int = 8192


class LettaDocumentQAMethod(MemGPTLettaMemoryMethod):
    """MemGPT agent loop over one question's local reference-document corpus."""

    name = "letta_docqa"

    def __init__(self, config: LettaDocumentQAConfig, answer_llm):
        config = replace(
            config,
            method_name=self.name if config.method_name == "memgpt_letta" else config.method_name,
            # Parent Letta helpers use the ``memories`` placeholder.  Keep the
            # shared QA prompt body while adapting only this interface name.
            prompt_template=config.answer_prompt,
        )
        super().__init__(config, answer_llm)
        self._document_source_map: dict[str, list[str]] = {}




    @staticmethod
    def _postprocess_answer(text: str, mode: str) -> str:
        if mode == "full":
            return str(text or "").strip()
        if mode == "first_sentence":
            return MemGPTLettaMemoryMethod._first_sentence(text)
        raise ValueError(f"Unsupported Letta document-QA answer_postprocess: {mode!r}")

    def _result_to_doc(self, result: dict[str, Any]):
        document = super()._result_to_doc(result)
        tags = document.metadata.get("tags") or []
        for tag in tags:
            tag_text = str(tag)
            if tag_text in self._document_source_map:
                document.metadata["source_ids"] = self._document_source_map[tag_text]
                document.metadata["input_mode"] = "document_qa"
                break
        return document

    def prepare_sample(self, sample: Sample) -> None:
        sample_id = sample.sample_id or sample.qid
        t0 = time.perf_counter()
        agent_id, agent_name = self._create_agent(sample_id)

        insert_count = 0
        skipped_empty = 0
        truncation_warnings: list[dict[str, Any]] = []
        self._document_source_map = {}
        # Document QA inserts document-level units, not conversation chunks.
        self._chunk_source_map = {}
        insert_t0 = time.perf_counter()
        for source_rank, document in enumerate(sample.context_docs):
            content = str(document.text or "").strip()
            if not content:
                skipped_empty += 1
                continue
            source_tag = f"document:{document.doc_id}"
            tags = [self.config.method_name, str(sample_id), source_tag]
            memory_text = content
            actual_tokens = self._approx_token_count(memory_text)
            if actual_tokens > self.config.max_archival_tokens:
                target_bytes = self.config.max_archival_tokens * 4
                encoded = memory_text.encode("utf-8")
                memory_text = encoded[:target_bytes].decode("utf-8", errors="ignore")
                truncation_warnings.append(
                    {
                        "source_id": document.doc_id,
                        "source_rank": source_rank,
                        "original_approx_tokens": actual_tokens,
                        "sent_approx_tokens": self._approx_token_count(memory_text),
                    }
                )
            self._document_source_map[source_tag] = [document.doc_id]
            self._request(
                "POST",
                f"/v1/agents/{agent_id}/archival-memory",
                json={"text": memory_text, "tags": tags},
            )
            insert_count += 1

        if self.config.archival_insert_sleep_s > 0:
            time.sleep(self.config.archival_insert_sleep_s)

        # This method owns its prepare_sample implementation, so it cannot
        # inherit the parent's agent-loop QA isolation call automatically.
        # Keep archival search attached, but remove conversation/history and
        # memory-mutation tools before answering independent benchmark queries.
        if self.config.answer_mode in MEMGPT_PAPER_MODES:
            self._configure_isolated_qa(agent_id)

        self._current_sample_id = sample_id
        self._current_agent_id = agent_id
        self._current_agent_name = agent_name
        self._current_recall_memories = []
        # Parent _result_to_doc checks this map before the document-specific
        # provenance map. Keep it populated for compatibility with the trace.
        self._session_turn_ids_map = dict(self._document_source_map)
        self._last_prepare_stats = {
            "prepare_latency_ms": (time.perf_counter() - t0) * 1000.0,
            "archival_insert_call_count": insert_count,
            "archival_insert_latency_ms": (time.perf_counter() - insert_t0) * 1000.0,
            "n_source_documents": len(sample.context_docs),
            "n_empty_documents_skipped": skipped_empty,
            "input_mode": "document_qa",
            "archival_memory_unit": "one_nonempty_source_document_per_passage",
            "prepare_token_usage_available": False,
            "max_archival_tokens": self.config.max_archival_tokens,
            "archival_truncations": truncation_warnings,
        }
