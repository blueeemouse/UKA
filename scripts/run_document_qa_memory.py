"""Run a document-QA memory variant.

This runner is intentionally separate from conversation-memory scripts so the
HotpotQA/TriviaQA protocol cannot change existing LoCoMo/MAB experiments.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import random
import sys
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.frames import load_frames
from ragbench.data.loaders.graphrag_bench import load_graphrag_bench
from ragbench.data.loaders.multihoprag import load_multihoprag
from ragbench.data.loaders.msrs import load_msrs_story
from ragbench.data.loaders.natural_questions import (
    load_natural_questions,
    load_nq_open,
    load_nq_rear,
)
from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.data.loaders.twowiki import load_twowiki
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.core.types import Sample
from ragbench.methods.memory.document_qa import apply_msrs_story_answer_profile
from ragbench.retrievers.dense import DenseRetriever
from ragbench.methods.memory.mem0_g_state import (
    build_graph_state,
    load_graph_state,
    summarize_graph_build_metadata,
    validate_graph_state_for_run,
    write_graph_state,
)
from ragbench.pipelines.run_document_qa_benchmark import run_document_qa_benchmark
from ragbench.pipelines.run_document_qa_global import run_document_qa_global_benchmark


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        payload = yaml.safe_load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return payload


def _load_ref(section: dict[str, Any]) -> dict[str, Any]:
    ref = section.get("ref")
    if not ref:
        raise ValueError(f"Missing config ref: {section}")
    path = Path(str(ref))
    if not path.is_absolute():
        path = ROOT / path
    payload = _load_yaml(path)
    config = dict(payload.get("config") or {})
    overrides = section.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected mapping overrides for {ref}")
    config.update(overrides)
    payload["config"] = config
    return payload


def _symbol(path: str):
    module_name, symbol_name = path.split(":", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def _short_model_name(model: str | None) -> str:
    return Path(str(model or "unknown-model")).name.lower()


def _make_run_id(
    method_name: str,
    dataset_name: str,
    model_name: str,
    n_samples: int,
    seed: int,
    top_k: int | None,
) -> str:
    top_part = f"top{top_k}" if top_k is not None else "topna"
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    return f"{method_name}__{dataset_name}__{model_name}__n{n_samples}__seed{seed}__{top_part}__{stamp}"


def _load_samples(dataset: dict[str, Any]):
    config = dict(dataset["config"])
    loader = str(config.pop("loader"))
    if loader == "hotpotqa":
        return load_hotpotqa(config["path"], n_samples=config.get("n_samples"))
    if loader == "frames":
        return load_frames(
            config["root"],
            split=str(config.get("split", "test")),
            n_samples=config.get("n_samples"),
            article_cache=config.get("article_cache"),
            skip_missing_articles=bool(config.get("skip_missing_articles", False)),
        )
    if loader == "triviaqa":
        return load_triviaqa(
            config["path"],
            n_samples=config.get("n_samples"),
            max_search_results=int(config.get("max_search_results", 10)),
        )
    if loader == "twowiki":
        return load_twowiki(config["path"], n_samples=config.get("n_samples"))
    if loader == "graphrag_bench":
        return load_graphrag_bench(
            config["root"],
            subset=str(config["subset"]),
            n_samples=config.get("n_samples"),
            max_chars=int(config.get("chunk_chars", 1800)),
            overlap_chars=int(config.get("chunk_overlap_chars", 200)),
        )
    if loader == "multihoprag":
        return load_multihoprag(
            config["root"],
            n_samples=config.get("n_samples"),
            max_chars=int(config.get("chunk_chars", 1800)),
            overlap_chars=int(config.get("chunk_overlap_chars", 200)),
            attach_corpus=True,
        )
    if loader == "msrs_story":
        return load_msrs_story(
            config["root"],
            split=str(config.get("split", "test")),
            n_samples=config.get("n_samples"),
        )
    if loader == "nq_html":
        return load_natural_questions(
            config["path"],
            n_samples=config.get("n_samples"),
            skip_empty=bool(config.get("skip_empty", True)),
        )
    if loader == "nq_open":
        return load_nq_open(
            config["path"],
            config["corpus_path"],
            n_samples=config.get("n_samples"),
            skip_empty=bool(config.get("skip_empty", True)),
            corpus_format=str(config.get("corpus_format", "auto")),
            corpus_max_docs=config.get("corpus_max_docs"),
        )
    if loader == "nq_rear":
        return load_nq_rear(
            config["path"],
            config["corpus_path"],
            n_samples=config.get("n_samples"),
            skip_empty=bool(config.get("skip_empty", True)),
            corpus_max_docs=config.get("corpus_max_docs"),
        )
    raise ValueError(f"Unsupported document-QA loader: {loader}")


def _ensure_unique_sample_ids(samples: list[Sample]) -> None:
    """Make state namespaces deterministic when a loader repeats a qid."""
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.qid] = counts.get(sample.qid, 0) + 1
    for row_index, sample in enumerate(samples):
        if counts[sample.qid] > 1:
            sample.sample_id = f"{sample.qid}__row{row_index:04d}"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--llm-model")
    parser.add_argument("--memory-llm-base-url")
    parser.add_argument(
        "--max-corpus-docs",
        type=int,
        help="Smoke-only cap on shared corpus chunks; omitted for the full corpus.",
    )
    parser.add_argument(
        "--scope",
        choices=["sample", "subset", "shared"],
        default=None,
        help="Use shared/subset corpus lifecycle for shared-corpus datasets; otherwise sample.",
    )
    graph_state = parser.add_mutually_exclusive_group()
    graph_state.add_argument(
        "--save-graph-state",
        metavar="PATH",
        help="Build the Neo4j graph and save a reusable graph-state manifest.",
    )
    graph_state.add_argument(
        "--load-graph-state",
        metavar="PATH",
        help="Load a complete graph-state manifest and skip graph ingestion.",
    )
    parser.add_argument(
        "--allow-partial-graph-state",
        action="store_true",
        help="Explicitly allow loading a graph-state manifest with status=partial.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    experiment_path = Path(args.config).resolve()
    experiment = _load_yaml(experiment_path)
    method_payload = _load_ref(experiment["method"])
    dataset_payload = _load_ref(experiment["dataset"])
    llm_payload = _load_ref(experiment["llm"])
    embedder_payload = _load_ref(experiment["embedder"]) if experiment.get("embedder") else None
    method_config = dict(method_payload["config"])
    dataset_config = dict(dataset_payload["config"])
    llm_config = dict(llm_payload["config"])
    config_cls = _symbol(str(method_payload["config_class"]))
    config_field_names = {field.name for field in fields(config_cls)}

    if args.n_samples is not None:
        dataset_config["n_samples"] = args.n_samples
    if args.max_corpus_docs is not None and dataset_config.get("loader") in {"nq_open", "nq_rear"}:
        dataset_config["corpus_max_docs"] = args.max_corpus_docs
    dataset_payload["config"] = dataset_config
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.llm_model:
        llm_config["model"] = args.llm_model
    if args.memory_llm_base_url and "memory_llm_base_url" in config_field_names:
        method_config["memory_llm_base_url"] = args.memory_llm_base_url
    if embedder_payload and "memory_embedding_model" in config_field_names:
        method_config["memory_embedding_model"] = embedder_payload["config"]["model_name_or_path"]

    seed = int(experiment.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    method_name = str(method_config.get("method_name") or method_payload["name"])
    dataset_name = str(experiment.get("dataset_name") or dataset_payload["name"])
    samples = list(_load_samples(dataset_payload))
    _ensure_unique_sample_ids(samples)
    dataset_loader = str(dataset_config.get("loader"))
    scope = args.scope or dataset_config.get("corpus_scope") or (
        "shared" if dataset_loader in {"nq_open", "nq_rear"} else "sample"
    )
    apply_msrs_story_answer_profile(
        method_config,
        config_field_names,
        dataset_config,
        answer_stage=str(method_payload.get("answer_stage", "external")),
    )
    if scope in {"subset", "shared"} and dataset_loader not in {
        "graphrag_bench", "multihoprag", "msrs_story", "nq_open", "nq_rear"
    }:
        raise ValueError("--scope subset/shared is supported only for shared-corpus document-QA loaders")
    if args.max_corpus_docs is not None:
        if scope not in {"subset", "shared"}:
            raise ValueError("--max-corpus-docs requires --scope subset or --scope shared")
        if args.max_corpus_docs <= 0:
            raise ValueError("--max-corpus-docs must be positive")
        if samples:
            limited_docs = list(samples[0].context_docs[: args.max_corpus_docs])
            samples = [
                replace(
                    sample,
                    context_docs=limited_docs,
                    metadata={**sample.metadata, "smoke_corpus_doc_limit": args.max_corpus_docs},
                )
                for sample in samples
            ]
    run_id = args.run_id or _make_run_id(
        method_name,
        dataset_name,
        _short_model_name(llm_config.get("model")),
        len(samples),
        seed,
        int(method_config["top_k"]) if method_config.get("top_k") is not None else None,
    )
    if "dataset_name" in config_field_names:
        method_config["dataset_name"] = dataset_name
    if "memory_dir" in config_field_names:
        method_config["memory_dir"] = str(output_dir / "runtime" / method_name / run_id)
    if "run_id" in config_field_names:
        method_config["run_id"] = run_id

    corpus_sample: Sample | None = None
    if scope in {"subset", "shared"}:
        if not samples:
            raise ValueError("Cannot run a subset-scoped benchmark with zero samples")
        corpus_sample = Sample(
            qid=f"{dataset_name}::corpus",
            question="",
            answers=[],
            context_docs=list(samples[0].context_docs),
            metadata={
                "dataset": dataset_name,
                "subset": dataset_config.get("subset"),
                "corpus_scope": scope,
                "smoke_corpus_doc_limit": args.max_corpus_docs,
            },
            sample_id=f"{dataset_name}::corpus",
        )

    graph_state_path: Path | None = None
    graph_state: dict[str, Any] | None = None
    state_sample_ids = [
        str(corpus_sample.sample_id or corpus_sample.qid)
        if corpus_sample is not None
        else str(sample.sample_id or sample.qid)
        for sample in ([corpus_sample] if corpus_sample is not None else samples)
        if sample is not None
    ]
    if args.save_graph_state or args.load_graph_state:
        if method_config.get("graph_provider") != "neo4j":
            raise ValueError("Mem0-G graph state save/load currently requires graph_provider=neo4j")
        if args.load_graph_state:
            graph_state_path = Path(args.load_graph_state).resolve()
            graph_state = load_graph_state(
                graph_state_path,
                allow_partial=args.allow_partial_graph_state,
            )
            if graph_state.get("status") == "partial":
                print(
                    "WARNING: explicitly reusing a partial Mem0-G graph; "
                    "graph coverage/quality may be incomplete"
                )
            if graph_state.get("neo4j_url"):
                method_config["neo4j_url"] = graph_state["neo4j_url"]
            if graph_state.get("neo4j_database"):
                method_config["neo4j_database"] = graph_state["neo4j_database"]
            method_config.update(
                {
                    "graph_state_mode": "load",
                    "graph_state_path": str(graph_state_path),
                    "loaded_graph_state": graph_state,
                }
            )
        else:
            graph_state_path = Path(args.save_graph_state).resolve()
            method_config.update(
                {
                    "graph_state_mode": "build",
                    "graph_state_path": str(graph_state_path),
                }
            )
        state_config = config_cls(**method_config)
        if graph_state is not None:
            validate_graph_state_for_run(
                graph_state,
                config=state_config,
                dataset_name=dataset_name,
                sample_ids=state_sample_ids,
                scope="document_qa",
                corpus_scope=scope,
            )
        else:
            write_graph_state(
                graph_state_path,
                build_graph_state(
                    config=state_config,
                    dataset_name=dataset_name,
                    sample_ids=state_sample_ids,
                    status="building",
                    run_id=run_id,
                    scope="document_qa",
                    corpus_scope=scope,
                ),
            )

    method_cls = _symbol(str(method_payload["class"]))
    answer_llm = LocalVLLMClient(**llm_config)
    method_kwargs: dict[str, Any] = {
        "config": config_cls(**method_config),
        "answer_llm": answer_llm,
    }
    if getattr(method_cls, "requires_shared_retriever", False):
        if embedder_payload is None:
            raise ValueError(
                f"{method_name} requires an embedder.ref for the shared retriever"
            )
        method_kwargs["retriever"] = DenseRetriever(**embedder_payload["config"])
    method = method_cls(**method_kwargs)
    print(f"Loaded {len(samples)} {dataset_name} samples; running {method_name}: {run_id}")
    if corpus_sample is not None:
        metrics = run_document_qa_global_benchmark(
            method,
            samples,
            corpus_sample,
            output_dir,
            run_id,
            corpus_scope=scope,
        )
    else:
        metrics = run_document_qa_benchmark(method, samples, output_dir, run_id)

    if args.save_graph_state:
        graph_state_path = Path(args.save_graph_state).resolve()
        graph_stats = summarize_graph_build_metadata(
            output_dir / "metadata" / f"{run_id}.jsonl",
            state_sample_ids,
        )
        state_config = config_cls(**method_config)
        status = "complete" if graph_stats["complete"] else "partial"
        write_graph_state(
            graph_state_path,
            build_graph_state(
                config=state_config,
                dataset_name=dataset_name,
                sample_ids=state_sample_ids,
                status=status,
                run_id=run_id,
                graph_stats=graph_stats,
                scope="document_qa",
                corpus_scope=scope,
            ),
        )
        if status != "complete":
            print(f"WARNING: graph state was saved as partial: {graph_state_path}")

    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{run_id}.config.json").write_text(json.dumps({
        "run_id": run_id,
        "experiment_path": str(experiment_path),
        "experiment": experiment,
        "method_config": method_config,
        "dataset_config": dataset_config,
        "llm_config": llm_config,
        "embedder_config": embedder_payload["config"] if embedder_payload else None,
        "argv": [sys.executable, *sys.argv],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
