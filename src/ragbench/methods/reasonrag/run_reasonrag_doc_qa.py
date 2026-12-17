"""Run ReasonRAG on document-QA benchmarks through the shared pipelines."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from ragbench.core.types import Sample  # noqa: E402
from ragbench.data.benchmark import load_benchmark_samples  # noqa: E402
from ragbench.llm.local_vllm import LocalVLLMClient  # noqa: E402
from ragbench.methods.reasonrag.reasonrag import ReasonRAG, ReasonRAGConfig  # noqa: E402
from ragbench.pipelines.run_document_qa_benchmark import (  # noqa: E402
    _ensure_unique_sample_ids,
    run_document_qa_benchmark,
)
from ragbench.pipelines.run_document_qa_global import (  # noqa: E402
    run_document_qa_global_benchmark,
)
from ragbench.retrievers.dense import DenseRetriever  # noqa: E402
from scripts.runners._machine_config import load_config_yaml  # noqa: E402

_DOC_QA_LOADERS = frozenset({"hotpotqa", "twowiki", "nq_rear", "graphrag_bench", "msrs_story"})
_SHARED_CORPUS_LOADERS = frozenset({"nq_rear", "graphrag_bench", "msrs_story"})


def _load_ref(section: dict[str, Any]) -> dict[str, Any]:
    ref = section.get("ref")
    if not ref:
        raise ValueError(f"Missing config ref: {section}")
    path = Path(str(ref))
    if not path.is_absolute():
        path = ROOT / path
    payload = load_config_yaml(path, ROOT)
    config = dict(payload.get("config") or {})
    overrides = section.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected mapping overrides for {ref}")
    config.update(overrides)
    payload["config"] = config
    return payload


def _rebase_data_root(dataset_config: dict[str, Any], data_root: str) -> None:
    old_root = (ROOT / "data" / "benchmark").resolve()
    new_root = Path(data_root).expanduser()
    for key, value in list(dataset_config.items()):
        if isinstance(value, str):
            try:
                relative = Path(value).expanduser().resolve().relative_to(old_root)
                dataset_config[key] = str(new_root / relative)
            except ValueError:
                pass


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


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path.")
    parser.add_argument("--data-root", help="Rebase historical /benchmark paths under this directory.")
    parser.add_argument("--n-samples", type=int)
    parser.add_argument(
        "--sample-start",
        type=int,
        default=0,
        help="Inclusive deterministic row offset after dataset loading.",
    )
    parser.add_argument(
        "--sample-end",
        type=int,
        default=None,
        help="Exclusive deterministic row offset after dataset loading.",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--llm-api-key")
    parser.add_argument("--embed-model")
    parser.add_argument("--device")
    parser.add_argument("--top-k", type=int)
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send enable_thinking=false to Qwen-compatible chat endpoints.",
    )
    parser.add_argument(
        "--scope",
        choices=("sample", "subset", "shared"),
        default=None,
        help="Use shared/subset corpus lifecycle for shared-corpus datasets; otherwise sample.",
    )
    parser.add_argument(
        "--max-corpus-docs",
        type=int,
        help="Smoke-only cap on shared corpus chunks; omitted for the full corpus.",
    )
    parser.add_argument(
        "--max-context-docs",
        type=int,
        help="Smoke-only cap on documents passed to a sample's prepare stage.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    experiment_path = Path(args.config).expanduser().resolve()
    experiment = load_config_yaml(experiment_path, ROOT)
    method_payload = _load_ref(experiment["method"])
    dataset_payload = _load_ref(experiment["dataset"])
    llm_payload = _load_ref(experiment["llm"])
    if not experiment.get("embedder"):
        raise ValueError("ReasonRAG DocQA runner requires an embedder.ref")
    embedder_payload = _load_ref(experiment["embedder"])

    method_config = dict(method_payload.get("config") or {})
    dataset_config = dict(dataset_payload.get("config") or {})
    llm_config = dict(llm_payload.get("config") or {})
    embedder_config = dict(embedder_payload.get("config") or {})

    method_overrides = (experiment.get("method") or {}).get("overrides") or {}
    retriever_section = experiment.get("retriever") or {}
    if (
        isinstance(retriever_section, dict)
        and retriever_section.get("top_k") is not None
        and "top_k" not in method_overrides
    ):
        method_config["top_k"] = int(retriever_section["top_k"])
    if experiment.get("answer_max_tokens") is not None and "answer_max_tokens" not in method_overrides:
        method_config["answer_max_tokens"] = int(experiment["answer_max_tokens"])
    if experiment.get("answer_prompt_profile") is not None and "answer_prompt_profile" not in method_overrides:
        method_config["answer_prompt_profile"] = str(experiment["answer_prompt_profile"])

    dataset_loader = str(dataset_config.get("loader") or dataset_payload.get("loader") or "")
    if dataset_loader not in _DOC_QA_LOADERS:
        raise ValueError(f"Unsupported document-QA loader: {dataset_loader}")

    if args.data_root:
        _rebase_data_root(dataset_config, args.data_root)
    if args.n_samples is not None:
        dataset_config["n_samples"] = args.n_samples
    if args.max_corpus_docs is not None and dataset_loader == "nq_rear":
        dataset_config["corpus_max_docs"] = args.max_corpus_docs
    dataset_payload["config"] = dataset_config

    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.llm_model:
        llm_config["model"] = args.llm_model
    if args.llm_api_key:
        llm_config["api_key"] = args.llm_api_key
    if args.disable_thinking:
        llm_config["extra_body"] = {
            **dict(llm_config.get("extra_body") or {}),
            "chat_template_kwargs": {
                **dict((llm_config.get("extra_body") or {}).get("chat_template_kwargs") or {}),
                "enable_thinking": False,
            },
        }
    if args.embed_model:
        embedder_config["model_name_or_path"] = args.embed_model
    if args.device:
        embedder_config["device"] = args.device
    if args.top_k is not None:
        method_config["top_k"] = args.top_k

    seed = int(experiment.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    method_name = str(method_config.get("method_name") or method_payload.get("name") or "reasonrag")
    dataset_name = str(experiment.get("dataset_name") or dataset_payload.get("name") or dataset_loader)
    method_config["dataset_name"] = dataset_name

    samples = list(
        load_benchmark_samples(
            dataset_name,
            dataset_payload,
            args.n_samples,
            chunk_msrs=True,
            chunk_chars=int(dataset_config.get("chunk_chars", 1800)),
            chunk_overlap_chars=int(dataset_config.get("chunk_overlap_chars", 200)),
        )
    )
    _ensure_unique_sample_ids(samples)
    if args.max_context_docs is not None:
        if args.max_context_docs <= 0:
            raise ValueError("--max-context-docs must be positive")
        samples = [
            replace(sample, context_docs=list(sample.context_docs[: args.max_context_docs]))
            for sample in samples
        ]
    sample_end = args.sample_end if args.sample_end is not None else len(samples)
    if args.sample_start < 0 or sample_end < args.sample_start or sample_end > len(samples):
        raise ValueError(
            f"Invalid sample range [{args.sample_start}, {sample_end}) for {len(samples)} loaded samples"
        )
    if args.sample_start or sample_end != len(samples):
        samples = samples[args.sample_start:sample_end]

    scope = (
        args.scope
        or dataset_config.get("corpus_scope")
        or experiment.get("corpus_scope")
        or ("shared" if dataset_loader in _SHARED_CORPUS_LOADERS else "sample")
    )
    if scope in {"subset", "shared"} and dataset_loader not in _SHARED_CORPUS_LOADERS:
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

    top_k = int(method_config["top_k"]) if method_config.get("top_k") is not None else None
    run_id = str(
        args.run_id
        or experiment.get("run_id")
        or _make_run_id(
            method_name,
            dataset_name,
            _short_model_name(llm_config.get("model")),
            len(samples),
            seed,
            top_k,
        )
    )

    config = ReasonRAGConfig(**method_config)
    answer_llm = LocalVLLMClient(**llm_config)
    retriever = DenseRetriever(**embedder_config)
    method = ReasonRAG(retriever=retriever, config=config, answer_llm=answer_llm)

    print(f"Loaded {len(samples)} {dataset_name} samples; running {method_name}: {run_id}")
    if scope in {"subset", "shared"}:
        if not samples:
            raise ValueError("Cannot run a shared-corpus benchmark with zero samples")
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
        metrics = run_document_qa_global_benchmark(
            method,
            samples,
            corpus_sample,
            output_dir,
            run_id,
            corpus_scope=scope,
            long_form_reference_policy=("best_rouge_l" if dataset_loader == "msrs_story" else "first"),
        )
    else:
        metrics = run_document_qa_benchmark(method, samples, output_dir, run_id)

    invocation_argv = [sys.executable, sys.argv[0], *argv] if argv is not None else [sys.executable, *sys.argv]
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{run_id}.config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment_path": str(experiment_path),
                "experiment": experiment,
                "method_config": method_config,
                "dataset_config": dataset_config,
                "llm_config": llm_config,
                "embedder_config": embedder_config,
                "corpus_scope": scope,
                "sample_range": [args.sample_start, sample_end],
                "n_samples": len(samples),
                "argv": invocation_argv,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
