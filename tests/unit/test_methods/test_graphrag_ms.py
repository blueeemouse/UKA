from pathlib import Path

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMResponse
from ragbench.methods.structure.graphrag_ms import (
    GraphRAGConfig,
    GraphRAGContext,
    MicrosoftGraphRAG,
    _select_hybrid_docs,
    _tokens,
)


class FakeLLM:
    model = "fake-model"
    base_url = "http://localhost:8000/v1"

    def __init__(self):
        self.calls = []

    def complete(self, prompt, *, system=None, max_tokens=256, temperature=0.0, stop=None):
        self.calls.append({
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": temperature,
        })
        return LLMResponse("short answer", prompt_tokens=11, completion_tokens=2)


def _sample() -> Sample:
    return Sample(
        qid="conversation-1",
        sample_id="conversation-1",
        question="",
        answers=[],
        context_docs=[
            Document("doc-a", "Alice likes tea.", title="Alice"),
            Document("doc-b", "Bob likes coffee.", title="Bob"),
        ],
    )


def test_hybrid_selection_uses_current_question_and_bridge_docs():
    docs = _sample().context_docs
    selected = _select_hybrid_docs(docs, "Who likes tea?", 1)
    assert [doc.doc_id for doc in selected] == ["doc-a"]


def test_main_hybrid_tokenization_and_graph_settings_are_preserved(tmp_path: Path):
    assert _tokens("hello_world an tea") == {"hello", "world", "tea"}
    method = MicrosoftGraphRAG(FakeLLM(), GraphRAGConfig(workspace_root=str(tmp_path)))
    assert method._settings()["embed_text"]["names"] == [
        "text_unit_text",
        "entity_description",
    ]


def test_answer_uses_framework_answer_limits_and_trace(tmp_path: Path):
    llm = FakeLLM()
    config = GraphRAGConfig(
        workspace_root=str(tmp_path),
        answer_max_tokens=37,
        temperature=0.25,
    )
    method = MicrosoftGraphRAG(llm, config)
    method._sample = _sample()
    method._graph = GraphRAGContext(tmp_path / "missing-output")
    method._prepare_meta = {"workspace": str(tmp_path), "index_reused": True}

    answer, trace = method.answer(Query(qid="conversation-1-q1", question="Who likes tea?"))

    # Sample.question is intentionally empty; the query passed to answer is
    # what drives hybrid source selection in the memory benchmark.
    assert answer.text == "short answer"
    assert llm.calls[0]["max_tokens"] == 37
    assert llm.calls[0]["temperature"] == 0.25
    assert trace.token_usage == {"prompt_tokens": 11, "completion_tokens": 2}
    assert trace.extra["query_method"] == "hybrid"
    assert trace.extra["answer_max_tokens"] == 37
