"""Shared CLI and benchmark execution for method-specific entry points."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from types import MethodType
from typing import Any, Callable

from scripts._machine_config import load_config_yaml
from ragbench.core.types import Sample
from ragbench.pipelines.run_document_qa_global import run_document_qa_global_benchmark
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark
from ragbench.pipelines.run_method import run_method

ROOT = Path(__file__).resolve().parents[1]

BENCHMARKS = {
    "hotpotqa": "hotpotqa.yaml",
    "nq_rear": "nq_rear.yaml",
    "twowikimultihopqa": "twowikimultihopqa.yaml",
    "graphrag_bench_medical": "graphrag_bench_medical.yaml",
    "graphrag_bench_novel": "graphrag_bench_novel.yaml",
    "msrs_story": "msrs_story.yaml",
    "locomo": "locomo.yaml",
    "mab_lme": "mab_lme.yaml",
}
SHARED_CORPUS = {"nq_rear", "graphrag_bench_medical", "graphrag_bench_novel", "msrs_story"}


def _yaml(path: Path) -> dict[str, Any]:
    value = load_config_yaml(path, ROOT)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def _attach_msrs_long_form_metrics(output_dir: Path, run_id: str) -> None:
    from ragbench.pipelines.run_document_qa_global import _long_form_metrics

    predictions = output_dir / "predictions" / f"{run_id}.jsonl"
    rows = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines() if line]
    metrics_path = output_dir / "metrics" / f"{run_id}.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.update(_long_form_metrics(rows, reference_policy="best_rouge_l"))
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_samples(benchmark: str, n_samples: int | None,
                  dataset_config: Path | None = None, *,
                  dataset_overrides: dict[str, Any] | None = None,
                  question_level: bool = False,
                  chunk_msrs: bool = False) -> list[Sample]:
    payload = _yaml(dataset_config or ROOT / "configs" / "datasets" / BENCHMARKS[benchmark])
    settings = dict(payload.get("config") or {})
    settings.update(dataset_overrides or {})
    if n_samples is not None and not (question_level and benchmark in {"locomo", "mab_lme"}):
        settings["n_samples"] = n_samples
    if benchmark in {"locomo", "mab_lme"}:
        from scripts._conversation_dataset import load_conversation_samples

        samples = load_conversation_samples(payload, settings)
        if question_level:
            if benchmark == "locomo":
                from ragbench.data.loaders.locomo import flatten_locomo_questions
                return flatten_locomo_questions(samples, n_samples=n_samples)
            from ragbench.data.loaders.memoryagentbench_longmemeval_s import flatten_mab_lme_questions
            return flatten_mab_lme_questions(samples, n_samples=n_samples)
        return samples
    loader_name = settings.pop("loader")
    loaders = {
        "hotpotqa": ("ragbench.data.loaders.hotpotqa", "load_hotpotqa"),
        "nq_rear": ("ragbench.data.loaders.nq_rear", "load_nq_rear"),
        "graphrag_bench": ("ragbench.data.loaders.graphrag_bench", "load_graphrag_bench"),
        "twowiki": ("ragbench.data.loaders.twowiki", "load_2wiki_multihop"),
        "msrs_story": ("ragbench.data.loaders.msrs", "load_msrs_story"),
    }
    module_name, function_name = loaders[loader_name]
    loader = getattr(importlib.import_module(module_name), function_name)
    if loader_name == "hotpotqa":
        path = settings.pop("path")
        settings.pop("split", None)
        return list(loader(path, **settings))
    if loader_name == "twowiki":
        path = Path(settings.pop("path"))
        return list(loader(path.parent, split=path.stem, **settings))
    if loader_name == "nq_rear":
        path = settings.pop("path")
        return list(loader(path, **settings))
    if loader_name == "graphrag_bench":
        settings.pop("corpus_scope", None)
        settings["max_chars"] = settings.pop("chunk_chars", 1800)
        settings["overlap_chars"] = settings.pop("chunk_overlap_chars", 200)
    if loader_name == "msrs_story":
        settings.pop("corpus_scope", None)
        settings.pop("answer_prompt_profile", None)
        settings.pop("answer_max_tokens", None)
        samples = list(loader(**settings))
        if chunk_msrs and samples:
            from ragbench.data.loaders.graphrag_bench import _chunk_text
            corpus = []
            for doc in samples[0].context_docs:
                corpus.extend(_chunk_text(doc.text, doc_prefix=doc.doc_id, title=doc.title,
                                          max_chars=1800, overlap_chars=200))
            for sample in samples:
                sample.context_docs = corpus
        return samples
    return list(loader(**settings))


def main(method_name: str, build: Callable, *, select_model: Callable | None = None,
         prepare: Callable | None = None, shared_mode: str = "sample", argv=None) -> int:
    """Run an adapter on a benchmark using the existing shared pipelines.

    shared_mode controls document corpus preparation: sample, prepare_once, or global.
    """
    parser = argparse.ArgumentParser(description=f"Run {method_name} on a benchmark.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--method", default=method_name, choices=(method_name,))
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS), required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--embed-model")
    parser.add_argument("--embedding-base-url", help="GraphRAG embedding API base URL")
    parser.add_argument("--drag-embedding-url")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)

    config = _yaml(args.config.resolve())
    model = args.llm_model or (select_model(args.benchmark, config) if select_model
                               else config["llm"]["model"])
    base_url = args.llm_base_url or config["llm"]["base_url"]
    if args.embed_model:
        config["embedding"]["model_name_or_path"] = args.embed_model
    if args.embedding_base_url:
        if method_name != "graphrag":
            parser.error("--embedding-base-url is supported by GraphRAG")
        config["graphrag"]["embedding_base_url"] = args.embedding_base_url
    if args.drag_embedding_url:
        config["drag"]["embedding_url"] = args.drag_embedding_url
    if args.device:
        config["embedding"]["device"] = args.device
    samples = _load_samples(args.benchmark, args.n_samples, args.dataset_config, chunk_msrs=True)
    if not samples:
        raise ValueError(f"No samples loaded for {args.benchmark}")
    is_shared = args.benchmark in SHARED_CORPUS
    method = build(args.benchmark, config, model, base_url, is_shared)
    if prepare:
        prepare(method, args.benchmark, model)
    run_id = args.run_id or f"{method_name}__{args.benchmark}__{Path(model).name}__n{len(samples)}__unified"
    output = Path(args.output_dir or config.get("output_dir") or ROOT / "results")
    print(f"Method={method_name}; benchmark={args.benchmark}; samples={len(samples)}; "
          f"scope={'shared' if is_shared else 'sample-local'}; model={model}; run_id={run_id}")
    if args.benchmark in {"locomo", "mab_lme"}:
        run_memory_benchmark(method, samples, output_dir=output, run_id=run_id,
                             save_traces=True, progress=True)
    elif is_shared and shared_mode == "global":
        run_document_qa_global_benchmark(
            method, samples, samples[0], output, run_id, corpus_scope="subset",
            long_form_reference_policy=("best_rouge_l" if args.benchmark == "msrs_story" else "first"),
        )
    else:
        if is_shared and shared_mode == "prepare_once":
            method.prepare_sample(samples[0])
            method.prepare_sample = MethodType(lambda self, sample: None, method)
        run_method(method, samples, output, run_id, save_traces=True, judge_llm=None)
        if args.benchmark == "msrs_story":
            _attach_msrs_long_form_metrics(output, run_id)
    return 0
