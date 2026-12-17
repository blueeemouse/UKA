"""RAT construction and entry point."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def build(benchmark, config, model, base_url, shared_corpus):
    from ragbench.llm.local_vllm import LocalVLLMClient
    from ragbench.methods.rat import RAT, RATConfig
    from ragbench.retrievers.dense import DenseRetriever

    settings = dict(config["rat"])
    top_k_by_benchmark = settings.pop("top_k_by_benchmark", {}) or {}
    settings["top_k"] = int(top_k_by_benchmark.get(benchmark, settings["top_k"]))
    return RAT(DenseRetriever(**dict(config["embedding"])),
               LocalVLLMClient(model=model, base_url=base_url), RATConfig(**settings))


def prepare(method, benchmark, model):
    if benchmark != "msrs_story":
        return
    from ragbench.core.types import Answer

    original_answer = method.answer
    summary_system = (
        "Write a coherent, evidence-grounded summary answering the question. "
        "Include relevant details from the supplied sources. Do not force a "
        "short entity answer. Do not invent facts. Return only the answer, "
        "without source identifiers."
    )

    def answer_with_summary(query):
        answer, trace = original_answer(query)
        context = "\n\n".join(f"{doc.title}\n{doc.text}" for doc in trace.retrieved_docs)
        response = method.llm.complete(
            f"Context:\n{context}\nQuestion: {query.question}",
            system=summary_system, max_tokens=1024, temperature=0,
        )
        trace.extra.update(intermediate_answer=answer.text, final_reader="shared-summary-reader")
        trace.raw_completion = response.text
        trace.token_usage["prompt_tokens"] = int(trace.token_usage.get("prompt_tokens", 0)) + response.prompt_tokens
        trace.token_usage["completion_tokens"] = int(trace.token_usage.get("completion_tokens", 0)) + response.completion_tokens
        return Answer(response.text), trace

    method.answer = answer_with_summary


def main(argv=None):
    from ragbench.data.benchmark import BENCHMARK_CONFIGS, SHARED_CORPORA, load_benchmark_samples
    from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark
    from ragbench.pipelines.run_method import run_method
    from scripts.runners._machine_config import load_config_yaml

    parser = argparse.ArgumentParser(description="Run RAT on a benchmark.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--method", choices=("rat",), default="rat")
    parser.add_argument("--benchmark", choices=sorted(BENCHMARK_CONFIGS), required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--embed-model")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)

    config = load_config_yaml(args.config.resolve(), ROOT)
    model = args.llm_model or config["llm"]["rat_model"]
    base_url = args.llm_base_url or config["llm"]["base_url"]
    if args.embed_model:
        config["embedding"]["model_name_or_path"] = args.embed_model
    if args.device:
        config["embedding"]["device"] = args.device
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
    run_id = args.run_id or f"rat__{args.benchmark}__{Path(model).name}__n{len(samples)}__unified"
    output = Path(args.output_dir or config.get("output_dir") or ROOT / "results")
    print(f"Method=rat; benchmark={args.benchmark}; samples={len(samples)}; "
          f"scope={'shared' if shared else 'sample-local'}; model={model}; run_id={run_id}")
    if args.benchmark in {"locomo", "mab_lme"}:
        run_memory_benchmark(method, samples, output_dir=output, run_id=run_id,
                             save_traces=True, progress=True)
    else:
        run_method(method, samples, output, run_id, save_traces=True, judge_llm=None,
                   prepare_shared=(lambda current, sample: current.prepare_sample(sample)) if shared else None,
                   long_form_reference_policy="best_rouge_l" if args.benchmark == "msrs_story" else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
