"""Run DRAG, Microsoft GraphRAG, RAPTOR and RAT baselines."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from types import MethodType
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
try:
    from _machine_config import load_config_yaml
except ModuleNotFoundError:
    from scripts._machine_config import load_config_yaml

from ragbench.core.types import Sample
from ragbench.llm.local_vllm import LocalVLLMClient
from ragbench.pipelines.run_document_qa_global import run_document_qa_global_benchmark
from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark
from ragbench.pipelines.run_method import run_method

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
METHODS = ("drag", "graphrag", "raptor", "rat")
SHARED_CORPUS = {"nq_rear", "graphrag_bench_medical", "graphrag_bench_novel", "msrs_story"}


class E5Remote:
    """Use the experiment's GPU embedding service with a bounded corpus cache."""

    def __init__(self, *args: Any, endpoint: str):
        self.endpoint = endpoint
        self.cache: dict[str, Any] = {}
        self.calls: list[dict[str, Any]] = []

    def _embed(self, texts: list[str], *, query: bool, cache: bool = False):
        import numpy as np

        payload = json.dumps({
            "kind": "e5", "texts": texts, "is_query": query, "cache": cache,
        }).encode()
        request = urllib.request.Request(
            self.endpoint, payload, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=1800) as response:
            result = json.load(response)
        return (np.load(result["path"], mmap_mode="r") if "path" in result
                else np.asarray(result["embeddings"], dtype=np.float32))

    def prepare(self, docs):
        self.docs = docs
        self.contents = [(doc.title or doc.doc_id) + "\n" + doc.text for doc in docs]
        if not self.contents:
            raise ValueError("DRAG received an empty sample corpus")
        digest = hashlib.sha256("\n".join(self.contents).encode()).hexdigest()
        if digest not in self.cache:
            self.cache[digest] = self._embed(self.contents, query=False, cache=True)
        self.embeddings = self.cache[digest]
        if len(self.cache) > 12:
            self.cache = {digest: self.embeddings}
        self.calls = []

    def search(self, query: str):
        import numpy as np

        scores = (self._embed([query], query=True) @ self.embeddings.T)[0]
        indices = np.argsort(-scores, kind="stable")[:3]
        results = [{
            "id": self.docs[i].doc_id, "contents": self.contents[i],
            "score": float(scores[i]),
        } for i in indices]
        self.calls.append({"query": query, "results": results})
        return results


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
    metrics.update(_long_form_metrics(rows, reference_policy="first"))
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_samples(benchmark: str, n_samples: int | None,
                  dataset_config: Path | None = None) -> list[Sample]:
    payload = _yaml(dataset_config or ROOT / "configs" / "datasets" / BENCHMARKS[benchmark])
    settings = dict(payload.get("config") or {})
    if n_samples is not None:
        settings["n_samples"] = n_samples
    if benchmark in {"locomo", "mab_lme"}:
        from scripts._conversation_dataset import load_conversation_samples

        return load_conversation_samples(payload, settings)
    loader_name = settings.pop("loader")
    loaders = {
        "hotpotqa": ("ragbench.data.loaders.hotpotqa", "load_hotpotqa"),
        "nq_rear": ("ragbench.data.loaders.nq_rear", "load_nq_rear"),
        "graphrag_bench": ("ragbench.data.loaders.graphrag_bench", "load_graphrag_bench"),
        "twowiki": ("ragbench.data.loaders.two_wiki_multihop", "load_2wiki_multihop"),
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
    return list(loader(**settings))


def _build_method(method_name: str, benchmark: str, config: dict[str, Any],
                  model: str, base_url: str):
    llm = LocalVLLMClient(model=model, base_url=base_url)
    embedding = dict(config["embedding"])
    if method_name == "drag":
        import ragbench.methods.agentic.drag as drag_module

        settings = config["drag"]
        class ConfiguredE5Remote(E5Remote):
            def __init__(self, *args: Any):
                super().__init__(*args, endpoint=settings["embedding_url"])

        drag_module.LocalE5Retriever = ConfiguredE5Remote
        method = drag_module.OfficialDRAG(
            settings["repo"], base_url, model, settings["embedding_model"],
            max_query_debate_rounds=int(settings["max_query_debate_rounds"]),
            max_answer_debate_rounds=int(settings["max_answer_debate_rounds"]),
        )
        method.provenance.update(
            retrieval_device="E5 remote embedding service",
            retrieval_scope="shared/question-local/conversation-local by dataset manifest",
        )
        return method
    if method_name == "rat":
        from ragbench.methods.process.rat import RAT, RATConfig
        from ragbench.retrievers.dense import DenseRetriever

        settings = dict(config["rat"])
        top_k_by_benchmark = settings.pop("top_k_by_benchmark", {}) or {}
        settings["top_k"] = int(top_k_by_benchmark.get(benchmark, settings["top_k"]))
        return RAT(DenseRetriever(**embedding), llm, RATConfig(**settings))
    if method_name == "raptor":
        from ragbench.methods.structure.raptor_qa_adapter import (
            RAPTORCachedQA, RAPTORCachedQAConfig,
        )
        from ragbench.retrievers.dense import DenseRetriever

        settings = dict(config["raptor"])
        manifests = settings.pop("qa_tree_manifests", {}) or {}
        msrs_system = settings.pop("msrs_story_qa_system_prompt")
        msrs_template = settings.pop("msrs_story_qa_prompt_template")
        msrs_tokens = settings.pop("msrs_story_answer_max_tokens")
        settings["qa_tree_manifest"] = manifests.get(benchmark)
        if benchmark == "msrs_story":
            settings.update(
                qa_system_prompt=msrs_system,
                qa_prompt_template=msrs_template,
                answer_max_tokens=int(msrs_tokens),
            )
        settings.update(
            cache_namespace=f"advanced-{benchmark}",
            embedding_model_id=embedding["model_name_or_path"],
            shared_corpus=benchmark in SHARED_CORPUS,
        )
        return RAPTORCachedQA(
            embedding_model=DenseRetriever(**embedding), answer_llm=llm,
            config=RAPTORCachedQAConfig(**settings),
        )
    from ragbench.methods.structure.graphrag_ms import GraphRAGConfig, MicrosoftGraphRAG

    settings = dict(config["graphrag"])
    settings.update(
        dataset_name=benchmark,
        run_id=f"advanced-{benchmark}",
        graphrag_llm_model=model,
        graphrag_llm_base_url=base_url,
        embedding_model=embedding["model_name_or_path"],
    )
    return MicrosoftGraphRAG(answer_llm=llm, config=GraphRAGConfig(**settings))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path,
                        help="Machine-overlaid dataset YAML selected by run.py.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS), required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--embed-model")
    parser.add_argument("--drag-embedding-url")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    args = parser.parse_args()

    config = _yaml(args.config.resolve())
    model = args.llm_model or (
        config["llm"]["rat_model"] if args.method == "rat"
        else config["llm"]["hotpotqa_model"]
        if args.method == "drag" and args.benchmark == "hotpotqa"
        else config["llm"]["model"]
    )
    base_url = args.llm_base_url or config["llm"]["base_url"]
    if args.embed_model:
        config["embedding"]["model_name_or_path"] = args.embed_model
    if args.drag_embedding_url:
        config["drag"]["embedding_url"] = args.drag_embedding_url
    if args.device:
        config["embedding"]["device"] = args.device
    samples = _load_samples(args.benchmark, args.n_samples, args.dataset_config)
    if not samples:
        raise ValueError(f"No samples loaded for {args.benchmark}")
    method = _build_method(args.method, args.benchmark, config, model, base_url)
    run_id = args.run_id or f"{args.method}__{args.benchmark}__{Path(model).name}__n{len(samples)}__unified"
    output = Path(args.output_dir or config.get("output_dir") or ROOT / "results")
    if args.method == "drag" and args.benchmark == "msrs_story":
        original_answer = method.answer
        summary_system = (
            "Write a coherent, evidence-grounded summary answering the question. "
            "Include relevant details from the supplied sources. Do not force a "
            "short entity answer. Do not invent facts. Return only the answer, "
            "without source identifiers."
        )

        def answer_with_story_summary(query):
            answer, trace = original_answer(query)
            context = "\n\n".join(
                f"{doc.title or doc.doc_id}\n{doc.text}" for doc in trace.retrieved_docs
            )
            response = method.generator.client.chat.completions.create(
                model=model, messages=[
                    {"role": "system", "content": summary_system},
                    {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {query.question}"},
                ], max_tokens=1024, temperature=0, seed=2024,
            )
            final_text = response.choices[0].message.content or ""
            trace.extra["method_raw_answer"] = answer.text
            trace.extra["summary_readout"] = {
                "output": final_text, "usage": response.usage.model_dump(),
                "finish_reason": response.choices[0].finish_reason,
            }
            trace.token_usage["prompt_tokens"] = int(trace.token_usage.get("prompt_tokens", 0)) + response.usage.prompt_tokens
            trace.token_usage["completion_tokens"] = int(trace.token_usage.get("completion_tokens", 0)) + response.usage.completion_tokens
            return type(answer)(final_text), trace

        method.answer = answer_with_story_summary
    print(f"Method={args.method}; benchmark={args.benchmark}; samples={len(samples)}; "
          f"scope={'shared' if args.benchmark in SHARED_CORPUS else 'sample-local'}; "
          f"model={model}; run_id={run_id}")
    if args.benchmark in {"locomo", "mab_lme"}:
        run_memory_benchmark(method, samples, output_dir=output, run_id=run_id,
                             save_traces=True, progress=True)
    elif args.method == "graphrag" and args.benchmark in SHARED_CORPUS:
        run_document_qa_global_benchmark(
            method, samples, samples[0], output, run_id,
            corpus_scope="subset", long_form_reference_policy="first",
        )
    else:
        if args.method == "rat" and args.benchmark in SHARED_CORPUS:
            method.prepare_sample(samples[0])
            method.prepare_sample = MethodType(lambda self, sample: None, method)
        run_method(method, samples, output, run_id, save_traces=True, judge_llm=None)
        if args.benchmark == "msrs_story":
            _attach_msrs_long_form_metrics(output, run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
