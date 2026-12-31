"""DRAG construction and entry point."""
from __future__ import annotations

import hashlib
import json
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


class E5Remote:
    """Use the embedding service with a bounded corpus cache."""

    def __init__(self, *args, endpoint):
        self.endpoint = endpoint
        self.cache = {}
        self.calls = []

    def _embed(self, texts, *, query, cache=False):
        import numpy as np

        payload = json.dumps({"kind": "e5", "texts": texts, "is_query": query, "cache": cache}).encode()
        request = urllib.request.Request(self.endpoint, payload, {"Content-Type": "application/json"})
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

    def search(self, query):
        import numpy as np

        scores = (self._embed([query], query=True) @ self.embeddings.T)[0]
        indices = np.argsort(-scores, kind="stable")[:3]
        results = [{"id": self.docs[i].doc_id, "contents": self.contents[i],
                    "score": float(scores[i])} for i in indices]
        self.calls.append({"query": query, "results": results})
        return results


def build(benchmark, config, model, base_url, shared_corpus):
    import methods.drag.method as drag_module

    settings = config["drag"]

    class ConfiguredE5Remote(E5Remote):
        def __init__(self, *args):
            super().__init__(*args, endpoint=settings["embedding_url"])

    drag_module.LocalE5Retriever = ConfiguredE5Remote
    method = drag_module.OfficialDRAG(
        settings["repo"], base_url, model, settings["embedding_model"],
        max_query_debate_rounds=int(settings["max_query_debate_rounds"]),
        max_answer_debate_rounds=int(settings["max_answer_debate_rounds"]),
        tokenizer_model=settings.get("tokenizer_model"),
    )
    method.provenance.update(retrieval_device="E5 remote embedding service",
                             retrieval_scope="shared/question-local/conversation-local by dataset manifest")
    return method


def select_model(benchmark, config):
    return config["llm"]["hotpotqa_model" if benchmark == "hotpotqa" else "model"]


def prepare(method, benchmark, model):
    if benchmark != "msrs_story":
        return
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
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if "qwen3" in str(model).lower() else None
        response = method.generator.client.chat.completions.create(
            model=model, messages=[
                {"role": "system", "content": summary_system},
                {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {query.question}"},
            ], max_tokens=1024, temperature=0, seed=2024, extra_body=extra,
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


def main(argv=None):
    from benchmark.benchmark import BENCHMARK_CONFIGS, SHARED_CORPORA, load_benchmark_samples
    from utils.pipelines.run_memory_benchmark import run_memory_benchmark
    from utils.pipelines.run_method import run_method
    from utils.runners._machine_config import load_config_yaml

    parser = argparse.ArgumentParser(description="Run DRAG on a benchmark.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--method", choices=("drag",), default="drag")
    parser.add_argument("--benchmark", choices=sorted(BENCHMARK_CONFIGS), required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--tokenizer-model")
    parser.add_argument("--embed-model")
    parser.add_argument("--device")
    parser.add_argument("--drag-embedding-url")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)

    config = load_config_yaml(args.config.resolve(), ROOT)
    model = args.llm_model or select_model(args.benchmark, config)
    base_url = args.llm_base_url or config["llm"]["base_url"]
    if args.embed_model:
        config["embedding"]["model_name_or_path"] = args.embed_model
    if args.device:
        config["embedding"]["device"] = args.device
    if args.drag_embedding_url:
        config["drag"]["embedding_url"] = args.drag_embedding_url
    if args.tokenizer_model:
        config["drag"]["tokenizer_model"] = args.tokenizer_model
    dataset_path = args.dataset_config or ROOT / "configs" / "datasets" / BENCHMARK_CONFIGS[args.benchmark]
    dataset = load_config_yaml(dataset_path, ROOT)
    msrs = config.get("msrs_story") or {}
    samples = load_benchmark_samples(
        args.benchmark, dataset, args.n_samples, chunk_msrs=True,
        chunk_chars=int(msrs.get("chunk_chars", 1800)),
        chunk_overlap_chars=int(msrs.get("chunk_overlap_chars", 200)),
    )
    if not samples:
        raise ValueError(f"No samples loaded for {args.benchmark}")
    shared = args.benchmark in SHARED_CORPORA
    method = build(args.benchmark, config, model, base_url, shared)
    prepare(method, args.benchmark, model)
    run_id = args.run_id or f"drag__{args.benchmark}__{Path(model).name}__n{len(samples)}__unified"
    output = Path(args.output_dir or config.get("output_dir") or ROOT / "results")
    print(f"Method=drag; benchmark={args.benchmark}; samples={len(samples)}; "
          f"scope={'shared' if shared else 'sample-local'}; model={model}; run_id={run_id}")
    if args.benchmark in {"locomo", "mab_lme"}:
        run_memory_benchmark(method, samples, output_dir=output, run_id=run_id,
                             save_traces=True, progress=True)
    else:
        prepare_shared = (lambda m, s: m.prepare_sample(s)) if shared else None
        run_method(method, samples, output, run_id, save_traces=True, judge_llm=None,
                   prepare_shared=prepare_shared,
                   long_form_reference_policy="best_rouge_l" if args.benchmark == "msrs_story" else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
