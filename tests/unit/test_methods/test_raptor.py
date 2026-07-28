from __future__ import annotations

from pathlib import Path

import numpy as np

from ragbench.core.types import Document, Query, Sample
from ragbench.llm.base import LLMClient, LLMResponse
from ragbench.methods.structure.raptor import RAPTOR, RAPTORConfig


ROOT = Path(__file__).resolve().parents[3]


class FakeEmbedding:
    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            value = float(sum(ord(char) for char in text) % 97)
            rows.append([value + 1.0, value + 2.0, value + 3.0, value + 4.0])
        return np.asarray(rows, dtype=np.float32)


class FakeLLM(LLMClient):
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 256,
                 temperature: float = 0.0, stop: list[str] | None = None) -> LLMResponse:
        self.calls.append({"prompt": prompt, "system": system, "max_tokens": max_tokens})
        return LLMResponse(
            text="fake answer",
            prompt_tokens=7,
            completion_tokens=2,
        )


def _sample() -> Sample:
    return Sample(
        qid="conversation-1",
        sample_id="conversation-1",
        question="",
        answers=[],
        context_docs=[
            Document("turn-1", "Alice visited the museum and bought a blue notebook.", title="session_1"),
            Document("turn-2", "Bob later called Alice about the blue notebook.", title="session_1"),
            Document("turn-3", "They planned to meet again at the museum next week.", title="session_2"),
        ],
    )


def test_raptor_builds_once_and_answers_multiple_queries(tmp_path: Path) -> None:
    llm = FakeLLM()
    method = RAPTOR(
        embedding_model=FakeEmbedding(),
        answer_llm=llm,
        config=RAPTORConfig(
            source_path=str(ROOT / "third_party" / "raptor"),
            numba_cache_dir=str(tmp_path / "numba-cache"),
            top_k=2,
            tree_max_tokens=150,
            tree_num_layers=1,
        ),
    )

    method.prepare_sample(_sample())
    first_answer, first_trace = method.answer(Query("q1", "Who bought the notebook?"))
    second_answer, second_trace = method.answer(Query("q2", "Where did they plan to meet?"))

    assert first_answer.text == "fake answer"
    assert second_answer.text == "fake answer"
    assert len(llm.calls) == 2
    assert first_trace.extra["tree_node_count"] == 1
    assert first_trace.extra["context_doc_count"] == 3
    assert first_trace.extra["tree_build_latency_ms"] >= 0
    assert first_trace.token_usage == {"prompt_tokens": 7, "completion_tokens": 2}
    assert second_trace.extra["query_qid"] == "q2"


def test_raptor_preselection_is_sample_level_and_skips_empty_locomo_question(tmp_path: Path) -> None:
    method = RAPTOR(
        embedding_model=FakeEmbedding(),
        answer_llm=FakeLLM(),
        config=RAPTORConfig(
            source_path=str(ROOT / "third_party" / "raptor"),
            numba_cache_dir=str(tmp_path / "numba-cache"),
            preselect_top_docs=1,
        ),
    )

    method.prepare_sample(_sample())

    assert method._prepare_meta["preselection"]["reason"] == "sample_question_empty"
    assert method._prepare_meta["tree_doc_count"] == 3


def test_raptor_builds_summary_layer_with_mock_models(tmp_path: Path) -> None:
    llm = FakeLLM()
    sample = _sample()
    sample.context_docs = [
        Document(f"turn-{index}", f"Person {index} visited location {index} and saved fact {index}.", title="session_1")
        for index in range(6)
    ]
    method = RAPTOR(
        embedding_model=FakeEmbedding(),
        answer_llm=llm,
        config=RAPTORConfig(
            source_path=str(ROOT / "third_party" / "raptor"),
            numba_cache_dir=str(tmp_path / "numba-cache"),
            tiktoken_cache_dir="/raid5/lhz/tiktoken-cache",
            top_k=2,
            tree_max_tokens=12,
            tree_num_layers=2,
        ),
    )

    method.prepare_sample(sample)
    answer, trace = method.answer(Query("q1", "Which location was visited?"))

    assert answer.text == "fake answer"
    assert trace.extra["tree_node_count"] > len(sample.context_docs)
    assert trace.extra["tree_build_usage"]["prompt_tokens"] > 0
    assert len(llm.calls) > 1
