from __future__ import annotations

from pathlib import Path

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMResponse
from ragbench.methods.memory.mem0_g_document_qa import (
    Mem0GDocumentQAConfig,
    Mem0GDocumentQAMethod,
)


class _AnswerLLM:
    def complete(self, *_args, **_kwargs):
        return LLMResponse(text="answer")


class _Graph:
    def __init__(self):
        self.calls = []

    def search(self, query, filters, top_k):
        self.calls.append((query, filters, top_k))
        return [{"source": "alice", "relationship": "works_at", "destination": "acme"}]


class _Runtime:
    def __init__(self, with_graph: bool):
        self.graph = _Graph() if with_graph else None
        self.add_calls = []

    def add(self, **kwargs):
        self.add_calls.append(kwargs)
        return {
            "results": [{
                "id": "memory-1",
                "memory": "Alice works at Acme.",
                "metadata": {"source_id": "doc-1", "title": "Doc 1"},
            }],
            "relations": {"added_entities": ["alice"]},
        }

    def search(self, **_kwargs):
        return {
            "results": [{
                "id": "memory-1",
                "memory": "Alice works at Acme.",
                "metadata": {"source_id": "doc-1", "title": "Doc 1"},
                "score": 0.9,
            }]
        }


def _config(tmp_path: Path, mode: str) -> Mem0GDocumentQAConfig:
    return Mem0GDocumentQAConfig(
        memory_dir=str(tmp_path),
        graph_provider="neo4j",
        neo4j_url="bolt://localhost:7688",
        neo4j_database="mem0g-test",
        graph_state_mode=mode,
        loaded_graph_state={"status": "complete"} if mode == "load" else None,
    )


def _sample() -> Sample:
    return Sample(
        qid="q1",
        sample_id="dataset::corpus",
        question="Where does Alice work?",
        answers=["Acme"],
        context_docs=[Document(doc_id="doc-1", text="Alice works at Acme.", title="Doc 1")],
    )


def test_build_mode_uses_graph_runtime_for_ingest(tmp_path):
    method = Mem0GDocumentQAMethod(_config(tmp_path, "build"), _AnswerLLM())
    created = []
    runtime = _Runtime(with_graph=True)
    method._create_memory_runtime = lambda config, *, enable_graph=True: (  # type: ignore[method-assign]
        created.append(enable_graph) or runtime
    )

    method.prepare_sample(_sample())

    assert created == [True]
    assert len(runtime.add_calls) == 1
    assert method._last_prepare_stats["graph_ingest_skipped"] is False


def test_load_mode_ingests_vectors_but_searches_loaded_graph(tmp_path):
    method = Mem0GDocumentQAMethod(_config(tmp_path, "load"), _AnswerLLM())
    created = []
    vector_runtime = _Runtime(with_graph=False)
    graph_runtime = _Runtime(with_graph=True)

    def ensure_graph_runtime():
        method.graph_memory = graph_runtime

    method._ensure_graph_runtime = ensure_graph_runtime  # type: ignore[method-assign]
    method._create_memory_runtime = lambda config, *, enable_graph=True: (  # type: ignore[method-assign]
        created.append(enable_graph) or vector_runtime
    )

    method.prepare_sample(_sample())
    answer, trace = method.answer(Query(qid="q1", question="Where does Alice work?"))

    assert created == [False]
    assert len(vector_runtime.add_calls) == 1
    assert len(graph_runtime.graph.calls) == 1
    assert trace.extra["graph_reused"] is True
    assert trace.extra["graph_ingest_skipped"] is True
    assert trace.extra["n_graph_relations"] == 1
    assert answer.text == "answer"
