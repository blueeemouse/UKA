"""Microsoft GraphRAG construction and entry point."""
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
    from ragbench.methods.graphrag.graphrag_ms import GraphRAGConfig, MicrosoftGraphRAG

    settings = dict(config["graphrag"])
    msrs_prompt = settings.pop("msrs_story_local_search_prompt", "prompts/graphrag_msrs_story.txt")
    msrs_response_type = settings.pop("msrs_story_response_type", "A detailed summary")
    msrs_answer_tokens = settings.pop("msrs_story_answer_max_tokens", 1024)
    if benchmark == "msrs_story":
        settings.update(local_search_prompt=msrs_prompt, response_type=msrs_response_type,
                        answer_max_tokens=int(msrs_answer_tokens))
    settings.update(dataset_name=benchmark, run_id=f"advanced-{benchmark}",
                    graphrag_llm_model=model, graphrag_llm_base_url=base_url,
                    embedding_model=config["embedding"]["model_name_or_path"])
    return MicrosoftGraphRAG(answer_llm=LocalVLLMClient(model=model, base_url=base_url),
                             config=GraphRAGConfig(**settings))


def main(argv=None):
    from ragbench.data.benchmark import BENCHMARK_CONFIGS, SHARED_CORPORA, load_benchmark_samples
    from ragbench.pipelines.run_document_qa_global import run_document_qa_global_benchmark
    from ragbench.pipelines.run_memory_benchmark import run_memory_benchmark
    from ragbench.pipelines.run_method import run_method
    from scripts.runners._machine_config import load_config_yaml

    parser = argparse.ArgumentParser(description="Run GRAPHRAG on a benchmark.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--method", choices=("graphrag",), default="graphrag")
    parser.add_argument("--benchmark", choices=sorted(BENCHMARK_CONFIGS), required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--embed-model")
    parser.add_argument("--device")
    parser.add_argument("--embedding-base-url")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)

    config = load_config_yaml(args.config.resolve(), ROOT)
    model = args.llm_model or config["llm"]["model"]
    base_url = args.llm_base_url or config["llm"]["base_url"]
    if args.embed_model:
        config["embedding"]["model_name_or_path"] = args.embed_model
    if args.device:
        config["embedding"]["device"] = args.device
    if args.embedding_base_url:
        config["graphrag"]["embedding_base_url"] = args.embedding_base_url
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
    run_id = args.run_id or f"graphrag__{args.benchmark}__{Path(model).name}__n{len(samples)}__unified"
    output = Path(args.output_dir or config.get("output_dir") or ROOT / "results")
    print(f"Method=graphrag; benchmark={args.benchmark}; samples={len(samples)}; "
          f"scope={'shared' if shared else 'sample-local'}; model={model}; run_id={run_id}")
    if args.benchmark in {"locomo", "mab_lme"}:
        run_memory_benchmark(method, samples, output_dir=output, run_id=run_id,
                             save_traces=True, progress=True)
    elif shared:
        run_document_qa_global_benchmark(
            method, samples, samples[0], output, run_id, corpus_scope="subset",
            long_form_reference_policy="best_rouge_l" if args.benchmark == "msrs_story" else "first",
        )
    else:
        run_method(method, samples, output, run_id, save_traces=True, judge_llm=None,
                   long_form_reference_policy="best_rouge_l" if args.benchmark == "msrs_story" else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
