"""Run the four classic RAG baselines on configured document-QA benchmarks."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from types import MethodType
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
try:
    from _machine_config import load_config_yaml
except ModuleNotFoundError:
    from scripts._machine_config import load_config_yaml

from ragbench.core.types import Answer, Document, Sample, Trace
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.pipelines.run_method import run_method
from ragbench.retrievers.dense import DenseRetriever

DATASETS = {
    "hotpotqa": "hotpotqa.yaml",
    "nq_rear": "nq_rear.yaml",
    "graphrag_bench_medical": "graphrag_bench_medical.yaml",
    "graphrag_bench_novel": "graphrag_bench_novel.yaml",
    "twowikimultihopqa": "twowikimultihopqa.yaml",
    "msrs_story": "msrs_story.yaml",
}
METHOD_LABELS = {
    "naive_rag": "Naive RAG",
    "rerank_rag": "Rerank RAG",
    "subquery_rag": "SubQuery RAG",
    "adaptive_rag": "Adaptive-RAG",
}
_SECRET_KEY_PARTS = ("api_key", "password", "secret", "access_token", "auth_token")


def _redact_config(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: ("***" if any(part in key.lower() for part in _SECRET_KEY_PARTS)
                  else _redact_config(child))
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact_config(child) for child in value]
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    value = load_config_yaml(path, ROOT)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def _dataset_samples(benchmark: str, n_samples: int | None, chunk_chars: int,
                     chunk_overlap_chars: int,
                     dataset_config: Path | None = None) -> list[Sample]:
    payload = _read_yaml(dataset_config or ROOT / "configs" / "datasets" / DATASETS[benchmark])
    settings = dict(payload.get("config") or {})
    loader_name = settings.pop("loader", None) or payload.get("loader")
    if n_samples is not None:
        settings["n_samples"] = n_samples
    loaders = {
        "hotpotqa": ("ragbench.data.loaders.hotpotqa", "load_hotpotqa"),
        "nq_rear": ("ragbench.data.loaders.nq_rear", "load_nq_rear"),
        "graphrag_bench": ("ragbench.data.loaders.graphrag_bench", "load_graphrag_bench"),
        "twowiki": ("ragbench.data.loaders.two_wiki_multihop", "load_2wiki_multihop"),
        "msrs_story": ("ragbench.data.loaders.msrs", "load_msrs_story"),
    }
    if loader_name not in loaders:
        raise ValueError(f"Unsupported loader {loader_name!r} for {benchmark}")
    module_name, function_name = loaders[loader_name]
    loader = getattr(importlib.import_module(module_name), function_name)
    if loader_name == "twowiki":
        parquet_path = Path(settings.pop("path"))
        split = settings.pop("split", parquet_path.stem)
        samples = list(loader(parquet_path.parent, split=split, **settings))
    elif loader_name == "hotpotqa":
        path = settings.pop("path")
        settings.pop("split", None)
        samples = list(loader(path, **settings))
    elif loader_name == "nq_rear":
        questions_path = settings.pop("path")
        samples = list(loader(questions_path, **settings))
    elif loader_name == "graphrag_bench":
        settings.pop("corpus_scope", None)
        settings["max_chars"] = settings.pop("chunk_chars", 1800)
        settings["overlap_chars"] = settings.pop("chunk_overlap_chars", 200)
        samples = list(loader(**settings))
    elif loader_name == "msrs_story":
        settings.pop("corpus_scope", None)
        settings.pop("answer_prompt_profile", None)
        settings.pop("answer_max_tokens", None)
        samples = list(loader(**settings))
    else:
        samples = list(loader(**settings))

    # The selected MSRS-Story protocol indexes the shared, overlapping 1800
    # character chapter chunks used by the original main-table run.
    if benchmark == "msrs_story" and samples:
        from ragbench.data.loaders.graphrag_bench import _chunk_text

        corpus = []
        for doc in samples[0].context_docs:
            corpus.extend(_chunk_text(
                doc.text, doc_prefix=doc.doc_id, title=doc.title,
                max_chars=chunk_chars, overlap_chars=chunk_overlap_chars,
            ))
        for sample in samples:
            sample.context_docs = corpus
    return samples


def _load_provenance_cache(path: Path, method_name: str, samples: list[Sample]):
    payload = _read_yaml(path) if path.suffix in {".yaml", ".yml"} else json.loads(path.read_text())
    entry = next((item for item in payload["entries"]
                  if item.get("method") == METHOD_LABELS[method_name]
                  and item.get("dataset") == "hotpotqa"), None)
    if entry is None:
        raise ValueError(f"No HotpotQA trace record for {method_name} in {path}")
    trace_path = Path(entry["trace_path"])
    if not trace_path.is_file():
        raise FileNotFoundError(f"Cached HotpotQA trace is missing: {trace_path}")
    rows = {}
    with trace_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                rows[str(row["qid"])] = row
    expected = {sample.qid for sample in samples}
    missing = expected - rows.keys()
    if missing:
        raise ValueError(f"HotpotQA cache is missing {len(missing)} question IDs; first={sorted(missing)[:3]}")
    return rows, trace_path


def _attach_msrs_long_form_metrics(output_dir: Path, run_id: str) -> None:
    from ragbench.pipelines.run_document_qa_global import _long_form_metrics

    predictions = output_dir / "predictions" / f"{run_id}.jsonl"
    rows = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines() if line]
    metrics_path = output_dir / "metrics" / f"{run_id}.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.update(_long_form_metrics(rows, reference_policy="best_rouge_l"))
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


class FrozenContextReader:
    """Re-answer questions from the main-table no-guess prompts and contexts."""

    def __init__(self, method_name: str, llm: LocalVLLMClient, rows: dict[str, Any],
                 max_tokens: int, source: Path):
        self.name = method_name
        self.llm = llm
        self.rows = rows
        self.max_tokens = max_tokens
        self.source = source

    def prepare_sample(self, sample: Sample) -> None:
        return None

    def answer(self, query):
        row = self.rows[str(query.qid)]
        started = time.perf_counter()
        response = self.llm.complete(
            str(row["prompt"]), system=row.get("system_prompt"),
            max_tokens=self.max_tokens, temperature=0.0,
        )
        docs = [Document(
            doc_id=str(item.get("doc_id") or item.get("id") or f"cached-{i}"),
            title=str(item.get("title") or ""), text=str(item.get("text") or ""),
            score=item.get("score"),
        ) for i, item in enumerate(row.get("retrieved_docs") or [])]
        return Answer(response.text), Trace(
            retrieved_docs=docs, prompt=str(row["prompt"]),
            raw_completion=response.text,
            token_usage={"prompt_tokens": response.prompt_tokens,
                         "completion_tokens": response.completion_tokens},
            latency_ms=(time.perf_counter() - started) * 1000,
            extra={"retrieval_mode": "reuse", "source_trace": str(self.source)},
        )


def _build_method(method_name: str, llm: LocalVLLMClient,
                  embed_model: str, settings: dict[str, Any]):
    from ragbench.methods.classic.naive_rag import NaiveRAG, NaiveRAGConfig
    from ragbench.methods.process.adaptive_rag import AdaptiveRAG, AdaptiveRAGConfig
    from ragbench.methods.process.rerank_rag import RerankRAG, RerankRAGConfig
    from ragbench.methods.process.subquery_rag import SubQueryRAG, SubQueryRAGConfig
    from ragbench.retrievers.reranker import CrossEncoderReranker

    retriever = DenseRetriever(embed_model, device=settings.get("device"))
    common = {"max_tokens": int(settings["max_tokens"])}
    if method_name == "naive_rag":
        method = NaiveRAG(retriever, llm, NaiveRAGConfig(top_k=int(settings["top_k"]), **common))
    elif method_name == "rerank_rag":
        reranker = CrossEncoderReranker(
            settings["reranker_model"], device=settings.get("reranker_device")
        )
        method = RerankRAG(
            retriever, reranker, llm,
            RerankRAGConfig(
                retrieve_top_k=int(settings["retrieve_top_k"]),
                rerank_top_k=int(settings["rerank_top_k"]), **common,
            ),
        )
    elif method_name == "subquery_rag":
        method = SubQueryRAG(
            retriever, llm,
            SubQueryRAGConfig(
                top_k=int(settings["top_k"]),
                rerank_top_k=int(settings["rerank_top_k"]), **common,
            ),
        )
    elif method_name == "adaptive_rag":
        method = AdaptiveRAG(
            retriever, llm,
            AdaptiveRAGConfig(
                top_k=int(settings["top_k"]),
                multi_step_max_steps=int(settings["multi_step_max_steps"]),
                **common,
            ),
        )
    else:
        raise ValueError(f"Unsupported method: {method_name}")
    return method


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path,
                        help="Machine-overlaid dataset YAML selected by run.py.")
    parser.add_argument("--method", choices=sorted(METHOD_LABELS), required=True)
    parser.add_argument("--benchmark", choices=sorted(DATASETS), required=True)
    parser.add_argument("--retrieval-mode", choices=("reuse", "retrieve"), default=None,
                        help="HotpotQA only; default reuses the recorded no-guess retrieval context.")
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--llm-base-url")
    parser.add_argument("--llm-model")
    parser.add_argument("--embed-model")
    parser.add_argument("--device")
    parser.add_argument("--reranker-device")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = _read_yaml(config_path)
    settings = dict(config.get("retrieval") or {})
    if config.get("reranker"):
        settings["reranker_model"] = config["reranker"]["model_name_or_path"]
    if args.device:
        settings["device"] = args.device
    if args.reranker_device:
        settings["reranker_device"] = args.reranker_device
    n_samples = args.n_samples
    dataset_config_path = args.dataset_config or ROOT / "configs" / "datasets" / DATASETS[args.benchmark]
    dataset_payload = _read_yaml(dataset_config_path)
    dataset_settings = dict(dataset_payload.get("config") or {})
    if n_samples is not None:
        dataset_settings["n_samples"] = n_samples
    dataset_payload["config"] = dataset_settings
    samples = _dataset_samples(
        args.benchmark, n_samples,
        int((config.get("msrs_story") or {}).get("chunk_chars", 1800)),
        int((config.get("msrs_story") or {}).get("chunk_overlap_chars", 200)),
        dataset_config_path,
    )
    if not samples:
        raise ValueError(f"No samples loaded for {args.benchmark}")

    llm_config = dict(config["llm"])
    llm_config["model"] = args.llm_model or (
        llm_config["hotpotqa_model"] if args.benchmark == "hotpotqa"
        else llm_config["default_model"]
    )
    llm_config["base_url"] = args.llm_base_url or llm_config["base_url"]
    llm = LocalVLLMClient(model=llm_config["model"], base_url=llm_config["base_url"])

    retrieval_mode = args.retrieval_mode or (
        (config.get("hotpotqa") or {}).get("retrieval_mode", "reuse")
        if args.benchmark == "hotpotqa" else "retrieve"
    )
    if retrieval_mode == "reuse":
        if args.benchmark != "hotpotqa":
            raise ValueError("Cached retrieval reuse is currently defined only for HotpotQA")
        provenance = Path((config.get("hotpotqa") or {}).get("provenance_file", "docs/main_table_methods_provenance.json"))
        if not provenance.is_absolute():
            provenance = ROOT / provenance
        rows, trace_path = _load_provenance_cache(provenance, args.method, samples)
        method = FrozenContextReader(
            args.method, llm, rows, int(settings["max_tokens"]), trace_path,
        )
    else:
        method = _build_method(
            args.method, llm,
            args.embed_model or config["embedder"]["model_name_or_path"], settings,
        )
        shared_corpus = args.benchmark not in {"hotpotqa", "twowikimultihopqa"}
        if shared_corpus:
            method.retriever.index_documents(samples[0].context_docs)
            method.prepare_sample = MethodType(lambda self, sample: None, method)

        # MSRS-Story uses its benchmark-specific long-summary readout after
        # the RAG method has selected evidence, as in the recorded main run.
        if args.benchmark == "msrs_story":
            original_answer = method.answer
            summary_tokens = int((config.get("msrs_story") or {}).get("answer_max_tokens", 1024))
            summary_system = (
                "Write a coherent, evidence-grounded summary answering the question. "
                "Include relevant details from the supplied sources. Do not force a "
                "short entity answer. Do not invent facts. Return only the answer, "
                "without source identifiers."
            )

            def answer_with_summary(query):
                answer, trace = original_answer(query)
                context = "\n\n".join(
                    f"{doc.title or doc.doc_id}\n{doc.text}" for doc in trace.retrieved_docs
                )
                response = llm.complete(
                    f"Context:\n{context}\nQuestion: {query.question}",
                    system=summary_system, max_tokens=summary_tokens, temperature=0.0,
                )
                trace.extra.update(intermediate_answer=answer.text, final_reader="shared-summary-reader")
                trace.raw_completion = response.text
                trace.token_usage["prompt_tokens"] = int(trace.token_usage.get("prompt_tokens", 0)) + response.prompt_tokens
                trace.token_usage["completion_tokens"] = int(trace.token_usage.get("completion_tokens", 0)) + response.completion_tokens
                return Answer(response.text), trace

            method.answer = answer_with_summary

    output_dir = Path(args.output_dir or config.get("output_dir") or ROOT / "results")
    run_id = args.run_id or f"{args.method}__{args.benchmark}__qwen25-7b__n{len(samples)}__unified"
    print(f"Method={args.method}; benchmark={args.benchmark}; samples={len(samples)}; "
          f"scope={'question-local' if args.benchmark in {'hotpotqa', 'twowikimultihopqa'} else 'shared'}; "
          f"retrieval_mode={retrieval_mode}; model={llm_config['model']}; run_id={run_id}")
    run_method(method, samples, output_dir, run_id, save_traces=True, judge_llm=None)
    if args.benchmark == "msrs_story":
        _attach_msrs_long_form_metrics(output_dir, run_id)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "run_id": run_id,
        "method": args.method,
        "benchmark": args.benchmark,
        "experiment_config_path": str(config_path),
        "dataset_config_path": str(dataset_config_path.resolve()),
        "resolved": {
            "experiment": config,
            "dataset": dataset_payload,
            "run_config": {
                "invocation": {
                    "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                    "cwd": str(Path.cwd()),
                },
                "n_samples": len(samples),
                "retrieval_mode": retrieval_mode,
                "model": llm_config["model"],
                "llm_base_url": llm_config["base_url"],
                "embedding_model": args.embed_model or config["embedder"]["model_name_or_path"],
                "embedding_device": settings.get("device"),
                "reranker_model": settings.get("reranker_model"),
                "reranker_device": settings.get("reranker_device"),
                "output_dir": str(output_dir),
            },
        },
    }
    config_path_out = logs_dir / f"{run_id}.config.json"
    config_path_out.write_text(
        json.dumps(_redact_config(resolved), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
