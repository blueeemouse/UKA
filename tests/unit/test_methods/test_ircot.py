from __future__ import annotations

from ragbench.core.types import Document, Query
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.methods.process.ircot import IRCoTConfig, IRCoTRAG


class _FakeRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def index_documents(self, docs: list[Document]) -> None:
        self.docs = docs

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        self.queries.append(query)
        return [
            Document(
                doc_id=f"doc-{len(self.queries)}",
                title="Conversation",
                text=f"Evidence retrieved for: {query}",
                score=1.0,
            )
        ]


class _FakeLLM(LLMClient):
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "prompt": prompt,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return LLMResponse(self.responses.pop(0), prompt_tokens=3, completion_tokens=2)


def _method(llm: _FakeLLM, max_steps: int = 4) -> tuple[IRCoTRAG, _FakeRetriever]:
    retriever = _FakeRetriever()
    method = IRCoTRAG(
        retriever,
        llm,
        IRCoTConfig(max_steps=max_steps, top_k=1),
    )
    return method, retriever


def test_exit_controller_stops_when_llm_says_information_is_sufficient() -> None:
    # COT, sufficiency check, final answer.
    llm = _FakeLLM(["The context identifies the relevant event.", "YES", "final answer"])
    method, retriever = _method(llm)

    answer, trace = method.answer(Query("q1", "What happened?"))

    assert answer.text == "final answer"
    assert len(retriever.queries) == 1
    assert len(llm.calls) == 3
    assert trace.extra["sufficiency_checks"] == [
        {"step": 1, "sufficient": True, "raw_response": "YES"}
    ]
    assert trace.token_usage == {"prompt_tokens": 9, "completion_tokens": 6}


def test_exit_controller_continues_when_llm_says_information_is_insufficient() -> None:
    llm = _FakeLLM(
        [
            "The first fact is available.",
            "NO",
            "The second fact completes the chain.",
            "YES",
            "final answer",
        ]
    )
    method, retriever = _method(llm)

    answer, trace = method.answer(Query("q1", "What happened?"))

    assert answer.text == "final answer"
    assert len(retriever.queries) == 2
    assert retriever.queries[1] == "What happened?\nThe first fact is available."
    assert [check["sufficient"] for check in trace.extra["sufficiency_checks"]] == [False, True]
    assert len(llm.calls) == 5


def test_unknown_exit_controller_response_conservatively_continues() -> None:
    llm = _FakeLLM(["A fact.", "maybe", "another fact.", "YES", "final answer"])
    method, retriever = _method(llm, max_steps=2)

    _, trace = method.answer(Query("q1", "What happened?"))

    assert len(retriever.queries) == 2
    assert [check["sufficient"] for check in trace.extra["sufficiency_checks"]] == [False, True]
