"""Method-identity labelling for the MemGPT agent-loop adapter."""

from __future__ import annotations

import logging

from ragbench.methods.memory.letta import MemGPTLettaConfig, MemGPTLettaMemoryMethod


class _AnswerLLM:
    model = "/local/test-model"

    def complete(self, prompt, *, max_tokens, temperature):  # pragma: no cover - not called
        raise AssertionError("identity helpers must not call the answer LLM")


def _method(**overrides) -> MemGPTLettaMemoryMethod:
    config = MemGPTLettaConfig(**overrides)
    return MemGPTLettaMemoryMethod(config, _AnswerLLM())


def test_agent_loop_is_the_only_paper_aligned_identity():
    method = _method(answer_mode="agent_loop")
    identity = method._identity_trace_fields()

    assert method.method_family() == "memgpt_paper_agentloop"
    assert identity["method_family"] == "memgpt_paper_agentloop"
    assert identity["paper_aligned"] is True
    assert identity["paper_components"]["self_directed_tool_loop"] is True
    # C5 is declared out of scope for single-question benchmarks.
    assert identity["paper_components"]["queue_manager_memory_pressure"] is False
