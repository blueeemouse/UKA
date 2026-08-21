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
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.data.loaders.twowiki import load_twowiki
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.pipelines.run_document_qa_benchmark import run_document_qa_benchmark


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
    if loader == "triviaqa":
        return load_triviaqa(
            config["path"],
            n_samples=config.get("n_samples"),
            max_search_results=int(config.get("max_search_results", 10)),
        )
    if loader == "twowiki":
        return load_twowiki(config["path"], n_samples=config.get("n_samples"))
    raise ValueError(f"Unsupported document-QA loader: {loader}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--memory-llm-base-url")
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

    if args.n_samples is not None:
        dataset_config["n_samples"] = args.n_samples
    dataset_payload["config"] = dataset_config
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.memory_llm_base_url:
        method_config["memory_llm_base_url"] = args.memory_llm_base_url
    if embedder_payload:
        method_config["memory_embedding_model"] = embedder_payload["config"]["model_name_or_path"]

    seed = int(experiment.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    output_dir = Path(args.output_dir or experiment.get("output_dir") or ROOT / "results")
    method_name = str(method_config.get("method_name") or method_payload["name"])
    dataset_name = str(experiment.get("dataset_name") or dataset_payload["name"])
    samples = _load_samples(dataset_payload)
    run_id = args.run_id or _make_run_id(
        method_name,
        dataset_name,
        _short_model_name(llm_config.get("model")),
        len(samples),
        seed,
        int(method_config["top_k"]) if method_config.get("top_k") is not None else None,
    )
    config_cls = _symbol(str(method_payload["config_class"]))
    method_cls = _symbol(str(method_payload["class"]))
    config_field_names = {field.name for field in fields(config_cls)}
    if "memory_dir" in config_field_names:
        method_config["memory_dir"] = str(output_dir / "runtime" / method_name / run_id)
    if "run_id" in config_field_names:
        method_config["run_id"] = run_id
    answer_llm = LocalVLLMClient(**llm_config)
    method = method_cls(config=config_cls(**method_config), answer_llm=answer_llm)
    print(f"Loaded {len(samples)} {dataset_name} samples; running {method_name}: {run_id}")
    metrics = run_document_qa_benchmark(method, samples, output_dir, run_id)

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
