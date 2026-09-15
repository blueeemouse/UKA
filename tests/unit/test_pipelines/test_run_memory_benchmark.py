import json
from pathlib import Path

from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer, Document, Sample, Trace
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark


class _MemoryMethod(RAGMethod):
    def prepare_sample(self, sample):
        self._last_prepare_stats = {
            "prepare_latency_ms": 999.0,
            "prepare_document_count": len(sample.context_docs),
            "prepare_token_usage_available": False,
            "prepare_token_usage_source": "not_applicable",
        }

    def answer(self, query):
        return Answer("answer"), Trace(token_usage={})


def test_memory_runner_records_sample_ingest_metadata(tmp_path: Path):
    sample = Sample(
        qid="conversation-1",
        question="",
        answers=[],
        context_docs=[Document(doc_id="d1", text="context")],
        qa_items=[{"qid": "q1", "question": "question", "answers": ["answer"]}],
    )

    metrics = run_memory_benchmark(
        _MemoryMethod(), [sample], tmp_path, "memory-smoke", max_questions=1, progress=False
    )

    metadata_rows = [
        json.loads(line)
        for line in (tmp_path / "metadata" / "memory-smoke.jsonl").read_text().splitlines()
    ]
    trace_row = json.loads(
        (tmp_path / "traces" / "memory-smoke.jsonl").read_text().splitlines()[0]
    )
    assert metrics["prepare_records"] == 1
    assert metrics["prepare_errors"] == 0
    assert len(metadata_rows) == 1
    assert metadata_rows[0]["scope"] == "sample"
    assert 0 <= metadata_rows[0]["prepare_latency_ms"] < 999.0
    assert trace_row["extra"]["prepare_latency_ms"] >= 0
    assert "ingest_latency_total_ms" not in metrics
    assert "ingest_llm_prompt_tokens_total" not in metrics
    assert "avg_latency_ms" not in metrics
    assert "prompt_tokens_total" not in metrics
    assert "completion_tokens_total" not in metrics
