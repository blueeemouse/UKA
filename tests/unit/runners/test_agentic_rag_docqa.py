"""Exercise ReasonRAG, Search-R1, and StepSearch DocQA entries without live models."""
from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import pytest
import yaml

import run
from ragbench.core.types import Answer, Document, Sample, Trace

AGENTIC_METHODS = (
    ("reasonrag", "ReasonRAG", "ReasonRAGConfig"),
    ("search_r1", "SearchR1RAG", "SearchR1Config"),
    ("stepsearch", "StepSearchRAG", "StepSearchConfig"),
)
DOCQA_BENCHMARKS = (
    ("hotpotqa", "sample", 2),
    ("twowikimultihopqa", "sample", 2),
    ("nq_rear", "shared", 1),
    ("graphrag_bench_medical", "shared", 1),
    ("graphrag_bench_novel", "shared", 1),
    ("msrs_story", "shared", 1),
)


def _install_checkpoint_user_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    base_model_name: str = "Qwen2.5-7B-Instruct",
) -> Path:
    ckpt_root = tmp_path / "checkpoints"
    checkpoints = {}
    for method_name, _, _ in AGENTIC_METHODS:
        ckpt_dir = ckpt_root / method_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "config.json").write_text(
            json.dumps({"_name_or_path": base_model_name}),
            encoding="utf-8",
        )
        checkpoints[method_name] = str(ckpt_dir)
    user_yaml = tmp_path / "user.yaml"
    user_yaml.write_text(
        yaml.safe_dump({"models": {"checkpoints": checkpoints}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("RAGBENCH_USER_CONFIG", str(user_yaml))
    return ckpt_root


class _FakeRetriever:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.index_calls: list[list[Document]] = []

    def index_documents(self, documents: list[Document]) -> None:
        self.index_calls.append(list(documents))


class _FakeLLM:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model = kwargs.get("model", "fake-model")
        self.base_url = kwargs.get("base_url", "http://127.0.0.1:8000/v1")
        self.endpoint = kwargs.get("endpoint", "chat")


@pytest.mark.parametrize("method_name,class_name,config_class_name", AGENTIC_METHODS)
@pytest.mark.parametrize("benchmark,expected_scope,expected_prepares", DOCQA_BENCHMARKS)
def test_agentic_docqa_entries_construct_real_methods_and_dispatch_pipelines(
    method_name: str,
    class_name: str,
    config_class_name: str,
    benchmark: str,
    expected_scope: str,
    expected_prepares: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runner_rel, config_filename = run.RUNS[method_name, benchmark]
    assert runner_rel == f"src/ragbench/methods/{method_name}/run_{method_name}_doc_qa.py"
    source_text = (run.ROOT / runner_rel).read_text(encoding="utf-8")
    assert "run_document_qa_memory" not in source_text

    ckpt_root = _install_checkpoint_user_config(monkeypatch, tmp_path)
    entry = importlib.import_module(f"ragbench.methods.{method_name}.run_{method_name}_doc_qa")
    method_cls = getattr(entry, class_name)
    config_cls = getattr(entry, config_class_name)

    retrievers: list[_FakeRetriever] = []
    llms: list[_FakeLLM] = []
    constructed_methods = []
    original_init = method_cls.__init__

    def make_retriever(**kwargs):
        inst = _FakeRetriever(**kwargs)
        retrievers.append(inst)
        return inst

    def make_llm(**kwargs):
        inst = _FakeLLM(**kwargs)
        llms.append(inst)
        return inst

    def tracking_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        constructed_methods.append(self)

    docs = [Document(doc_id="doc-1", title="Title 1", text="Evidence text.")]
    samples = [
        Sample(
            qid=f"q{i}",
            question=f"Question {i}?",
            answers=["wrong reference", "expected answer"],
            context_docs=docs,
            metadata={"type": "story" if benchmark == "msrs_story" else "bridge"},
        )
        for i in range(2)
    ]
    loaded_calls = []

    def fake_load_samples(bench_name, payload, n_samples, **kwargs):
        loaded_calls.append((bench_name, payload, n_samples, kwargs))
        return list(samples)

    monkeypatch.setattr(entry, "DenseRetriever", make_retriever)
    monkeypatch.setattr(entry, "LocalVLLMClient", make_llm)
    monkeypatch.setattr(entry, "load_benchmark_samples", fake_load_samples)
    monkeypatch.setattr(method_cls, "__init__", tracking_init)
    monkeypatch.setattr(
        method_cls,
        "answer",
        lambda self, query: (
            Answer("expected answer"),
            Trace(
                retrieved_docs=docs,
                prompt=query.question,
                raw_completion="expected answer",
                token_usage={"prompt_tokens": 5, "completion_tokens": 2},
                latency_ms=1.5,
            ),
        ),
    )

    out_dir = tmp_path / "out"
    config_path = run.ROOT / "configs" / "experiments" / config_filename
    rc = entry.main(
        [
            "--config",
            str(config_path),
            "--output-dir",
            str(out_dir),
            "--run-id",
            "unit-run",
        ]
    )
    assert rc == 0
    assert len(constructed_methods) == 1
    built = constructed_methods[0]
    assert isinstance(built, method_cls)
    assert isinstance(built.config, config_cls)
    assert Path(built.config.checkpoint_path) == ckpt_root / method_name
    assert built.config.top_k == 3
    assert loaded_calls[0][3]["chunk_msrs"] is True

    # Verify MSRS vs standard method configuration preservation
    if method_name == "reasonrag":
        if benchmark == "msrs_story":
            assert built.config.answer_prompt_profile == "long_form"
            assert built.config.truncate_answer_at_period is False
            assert built.config.max_generation_tokens == 2048
            assert built.config.answer_max_tokens == 2048
        else:
            assert built.config.answer_prompt_profile == "short"
            assert built.config.truncate_answer_at_period is True
            assert built.config.answer_max_tokens == 128
    elif method_name == "search_r1":
        if benchmark == "msrs_story":
            assert built.config.max_generation_tokens == 2048
            assert built.config.max_observation_tokens == 500
            assert "provide a complete answer inside <answer> and </answer>" in built.config.prompt_template
        else:
            assert built.config.max_generation_tokens == 1024
            assert built.config.max_observation_tokens == 500
    elif method_name == "stepsearch":
        if benchmark == "msrs_story":
            assert built.config.answer_style == "long_form"
            assert built.config.max_generation_tokens == 2048
        else:
            assert built.config.answer_style == "concise"
            assert built.config.max_generation_tokens == 800

    # Verify prepare lifecycle & output artifacts
    assert len(retrievers[0].index_calls) == expected_prepares
    predictions = [
        json.loads(line)
        for line in (out_dir / "predictions" / "unit-run.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    metadata_rows = [
        json.loads(line)
        for line in (out_dir / "metadata" / "unit-run.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    metrics = json.loads((out_dir / "metrics" / "unit-run.json").read_text(encoding="utf-8"))
    run_log = json.loads((out_dir / "logs" / "unit-run.config.json").read_text(encoding="utf-8"))

    assert [row["prediction"] for row in predictions] == ["expected answer", "expected answer"]
    assert all(row["error"] is None for row in predictions)
    assert len(metadata_rows) == expected_prepares
    if expected_scope == "shared":
        assert metadata_rows[0]["scope"] == "corpus"
        assert metadata_rows[0]["sample_id"].endswith("::corpus")
        assert metrics["corpus_scope"] == "shared"
        expected_policy = "best_rouge_l" if benchmark == "msrs_story" else "first"
        assert metrics["long_form_reference_policy"] == expected_policy
        if benchmark == "msrs_story":
            assert metrics["long_form"]["rouge_l"] == 1.0
        else:
            assert metrics["long_form"]["rouge_l"] == 0.0
    else:
        assert all(item["scope"] == "sample" for item in metadata_rows)

    assert run_log["run_id"] == "unit-run"
    assert run_log["corpus_scope"] == expected_scope
    assert run_log["n_samples"] == 2
    assert run_log["sample_range"] == [0, 2]
    assert run_log["experiment_path"] == str(config_path.resolve())


def test_agentic_entry_supports_sample_slicing_duplicate_qids_cli_overrides_and_default_run_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_checkpoint_user_config(monkeypatch, tmp_path)
    entry = importlib.import_module("ragbench.methods.stepsearch.run_stepsearch_doc_qa")

    captured: dict[str, object] = {}

    def make_retriever(**kwargs):
        inst = _FakeRetriever(**kwargs)
        captured["retriever_kwargs"] = kwargs
        captured["retriever"] = inst
        return inst

    def make_llm(**kwargs):
        inst = _FakeLLM(**kwargs)
        captured["llm_kwargs"] = kwargs
        return inst

    docs = [Document(doc_id="d1", text="shared Novel chunk")]
    # Duplicate raw qid at index 0 and index 2 (simulating GraphRAG-Bench Novel)
    raw_samples = [
        Sample(qid="novel-dup", question="First?", answers=["a1"], context_docs=docs),
        Sample(qid="novel-unique", question="Second?", answers=["a2"], context_docs=docs),
        Sample(qid="novel-dup", question="Third?", answers=["a3"], context_docs=docs),
        Sample(qid="novel-tail", question="Fourth?", answers=["a4"], context_docs=docs),
    ]

    def fake_load(bench_name, payload, n_samples, **kwargs):
        captured["n_samples_arg"] = n_samples
        captured["dataset_n_samples"] = payload["config"].get("n_samples")
        return list(raw_samples[:n_samples])

    monkeypatch.setattr(entry, "DenseRetriever", make_retriever)
    monkeypatch.setattr(entry, "LocalVLLMClient", make_llm)
    monkeypatch.setattr(entry, "load_benchmark_samples", fake_load)
    monkeypatch.setattr(
        entry.StepSearchRAG,
        "answer",
        lambda self, query: (Answer("a2"), Trace(retrieved_docs=docs, token_usage={})),
    )

    out_dir = tmp_path / "sliced"
    config_path = run.ROOT / "configs" / "experiments" / "stepsearch_docqa_graphrag_bench_novel.yaml"
    assert (
        entry.main(
            [
                "--config",
                str(config_path),
                "--n-samples",
                "4",
                "--sample-start",
                "1",
                "--sample-end",
                "3",
                "--llm-model",
                "/models/Custom-StepSearch-7B-Instruct",
                "--llm-base-url",
                "http://127.0.0.1:9111/v1",
                "--embed-model",
                "/models/custom-minilm",
                "--device",
                "cuda:3",
                "--output-dir",
                str(out_dir),
            ]
        )
        == 0
    )

    assert captured["n_samples_arg"] == 4
    assert captured["dataset_n_samples"] == 4
    assert captured["llm_kwargs"]["model"] == "/models/Custom-StepSearch-7B-Instruct"
    assert captured["llm_kwargs"]["base_url"] == "http://127.0.0.1:9111/v1"
    assert captured["retriever_kwargs"]["model_name_or_path"] == "/models/custom-minilm"
    assert captured["retriever_kwargs"]["device"] == "cuda:3"

    log_files = list((out_dir / "logs").glob("*.config.json"))
    assert len(log_files) == 1
    run_log = json.loads(log_files[0].read_text(encoding="utf-8"))
    run_id = run_log["run_id"]
    assert re.match(
        r"^stepsearch__graphrag_bench_novel__custom-stepsearch-7b-instruct__n2__seed42__top3__\d{8}-\d{4}$",
        run_id,
    )
    assert run_log["sample_range"] == [1, 3]
    assert run_log["n_samples"] == 2

    pred_rows = [
        json.loads(line)
        for line in (out_dir / "predictions" / f"{run_id}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    # Duplicate qid at original row 2 keeps deterministic sample_id assigned pre-slice
    assert [row["qid"] for row in pred_rows] == ["novel-unique", "novel-dup"]
    assert [row["sample_id"] for row in pred_rows] == ["novel-unique", "novel-dup__row0002"]


def test_agentic_entry_chunks_msrs_corpus_via_shared_loader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_checkpoint_user_config(monkeypatch, tmp_path)
    msrs_root = tmp_path / "msrs_data"
    docs_dir = msrs_root / "story" / "documents"
    docs_dir.mkdir(parents=True)
    (docs_dir / "chapter_01.txt").write_text("A" * 2200, encoding="utf-8")
    (msrs_root / "story" / "queries_test.json").write_text(
        json.dumps(
            {
                "0": {
                    "query": "Summarize chapter 1.",
                    "answer": ["ref one", "target summary"],
                    "gold_documents": ["chapter_01"],
                }
            }
        ),
        encoding="utf-8",
    )

    user_path = Path(
        importlib.import_module("os").environ["RAGBENCH_USER_CONFIG"]
    )
    user_payload = yaml.safe_load(user_path.read_text(encoding="utf-8"))
    user_payload["datasets"] = {"msrs_story": {"root": str(msrs_root)}}
    user_path.write_text(yaml.safe_dump(user_payload), encoding="utf-8")

    entry = importlib.import_module("ragbench.methods.search_r1.run_search_r1_doc_qa")
    retrievers: list[_FakeRetriever] = []

    def make_retriever(**kwargs):
        inst = _FakeRetriever(**kwargs)
        retrievers.append(inst)
        return inst

    monkeypatch.setattr(entry, "DenseRetriever", make_retriever)
    monkeypatch.setattr(entry, "LocalVLLMClient", lambda **kwargs: _FakeLLM(**kwargs))
    monkeypatch.setattr(
        entry.SearchR1RAG,
        "answer",
        lambda self, query: (Answer("target summary"), Trace(retrieved_docs=[], token_usage={})),
    )

    out_dir = tmp_path / "msrs_out"
    config_path = run.ROOT / "configs" / "experiments" / "search_r1_docqa_msrs_story.yaml"
    assert (
        entry.main(
            [
                "--config",
                str(config_path),
                "--output-dir",
                str(out_dir),
                "--run-id",
                "msrs-chunk-check",
            ]
        )
        == 0
    )
    assert len(retrievers[0].index_calls) == 1
    indexed_chunks = retrievers[0].index_calls[0]
    assert len(indexed_chunks) == 2
    assert all(len(chunk.text) <= 1800 for chunk in indexed_chunks)


@pytest.mark.parametrize("method_name,_,__", AGENTIC_METHODS)
def test_agentic_entry_enforces_instruct_checkpoint_constraint(
    method_name: str,
    _: str,
    __: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_checkpoint_user_config(monkeypatch, tmp_path, base_model_name="Qwen2.5-7B-Base")
    entry = importlib.import_module(f"ragbench.methods.{method_name}.run_{method_name}_doc_qa")
    monkeypatch.setattr(entry, "DenseRetriever", lambda **kwargs: _FakeRetriever(**kwargs))
    monkeypatch.setattr(entry, "LocalVLLMClient", lambda **kwargs: _FakeLLM(**kwargs))
    monkeypatch.setattr(
        entry,
        "load_benchmark_samples",
        lambda *args, **kwargs: [
            Sample(qid="q0", question="Q?", answers=["A"], context_docs=[Document("d", "text")])
        ],
    )
    _, config_filename = run.RUNS[method_name, "hotpotqa"]
    with pytest.raises(ValueError, match="Instruct checkpoint"):
        entry.main(
            [
                "--config",
                str(run.ROOT / "configs" / "experiments" / config_filename),
                "--output-dir",
                str(tmp_path / "out"),
                "--run-id",
                "bad-ckpt",
            ]
        )
