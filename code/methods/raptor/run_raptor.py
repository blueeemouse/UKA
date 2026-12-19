"""RAPTOR construction and entry point."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def build(benchmark, config, model, base_url, shared_corpus):
    from utils.llm.local_vllm import LocalVLLMClient
    from methods.raptor.raptor_qa_adapter import RAPTORCachedQA, RAPTORCachedQAConfig
    from utils.retrievers.dense import DenseRetriever

    embedding = dict(config["embedding"])
    settings = dict(config["raptor"])
    manifests = settings.pop("qa_tree_manifests", {}) or {}
    msrs_system = settings.pop("msrs_story_qa_system_prompt")
    msrs_template = settings.pop("msrs_story_qa_prompt_template")
    msrs_tokens = settings.pop("msrs_story_answer_max_tokens")
    settings["qa_tree_manifest"] = manifests.get(benchmark)
    if benchmark == "msrs_story":
        settings.update(qa_system_prompt=msrs_system, qa_prompt_template=msrs_template,
                        answer_max_tokens=int(msrs_tokens))
    settings.update(cache_namespace=f"advanced-{benchmark}",
                    embedding_model_id=embedding["model_name_or_path"],
                    shared_corpus=shared_corpus)
    return RAPTORCachedQA(embedding_model=DenseRetriever(**embedding),
                          answer_llm=LocalVLLMClient(model=model, base_url=base_url),
                          config=RAPTORCachedQAConfig(**settings))


def main(argv=None):
    from benchmark.benchmark import BENCHMARK_CONFIGS, SHARED_CORPORA, load_benchmark_samples
    from utils.pipelines.run_memory_benchmark import run_memory_benchmark
    from utils.pipelines.run_method import run_method
    from utils.runners._machine_config import load_config_yaml

    parser = argparse.ArgumentParser(description="Run RAPTOR on a benchmark.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--method", choices=("raptor",), default="raptor")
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
    model = args.llm_model or config["llm"]["model"]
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
    run_id = args.run_id or f"raptor__{args.benchmark}__{Path(model).name}__n{len(samples)}__unified"
    output = Path(args.output_dir or config.get("output_dir") or ROOT / "results")
    print(f"Method=raptor; benchmark={args.benchmark}; samples={len(samples)}; "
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
