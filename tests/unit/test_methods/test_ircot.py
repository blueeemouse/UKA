from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.methods.process.ircot import IRCoTConfig, IRCoTRAG


class _FakeRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.docs: list[Document] = []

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


def test_answer_marker_stops_without_sufficiency_call() -> None:
    llm = _FakeLLM(["The context identifies the relevant event.", "So the answer is: event.", "final answer"])
    method, retriever = _method(llm)

    answer, trace = method.answer(Query("q1", "What happened?"))

    assert answer.text == "final answer"
    assert retriever.queries == ["happened?", "The context identifies the relevant event."]
    assert len(llm.calls) == 3
    assert trace.extra["stop_reason"] == "answer_marker"
    assert trace.token_usage == {"prompt_tokens": 9, "completion_tokens": 6}


def test_retrieval_uses_latest_valid_cot_sentence() -> None:
    llm = _FakeLLM(["The first fact is available.", "The second fact completes the chain.", "final answer"])
    method, retriever = _method(llm, max_steps=2)

    method.answer(Query("q1", "What happened?"))

    assert retriever.queries == ["happened?", "The first fact available."]


def test_reasoning_only_sentence_is_filtered_from_next_query() -> None:
    llm = _FakeLLM(["The first fact is available.", "Thus, the conclusion follows.", "final answer"])
    method, retriever = _method(llm, max_steps=2)

    _, trace = method.answer(Query("q1", "What happened?"))

    assert retriever.queries == ["happened?", "The first fact available."]
    assert trace.extra["stop_reason"] == "max_steps"


def test_empty_generation_is_a_defensive_stop() -> None:
    llm = _FakeLLM(["", "final answer"])
    method, retriever = _method(llm)

    _, trace = method.answer(Query("q1", "What happened?"))

    assert len(retriever.queries) == 1
    assert trace.extra["stop_reason"] == "empty_generation"


def test_prepare_records_dense_indexing_metadata_without_llm_tokens() -> None:
    llm = _FakeLLM([])
    method, retriever = _method(llm)
    sample = Sample(
        qid="s1",
        question="question",
        answers=["answer"],
        context_docs=[Document(doc_id="d1", text="one")],
    )

    method.prepare_sample(sample)
    metadata = method.get_prepare_metadata()

    assert len(retriever.docs) == 1
    assert metadata["prepare_document_count"] == 1
    assert metadata["prepare_chunk_count"] == 1
    assert metadata["prepare_token_usage_available"] is False
    assert metadata["prepare_token_usage_source"] == "not_applicable"
    assert metadata["prepare_llm_prompt_tokens"] is None
