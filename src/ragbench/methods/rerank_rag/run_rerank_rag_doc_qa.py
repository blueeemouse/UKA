"""Method entry point for the shared document-QA runner."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

def build_method(llm, embed_model, settings):
    from ragbench.methods.rerank_rag.rerank_rag import RerankRAG, RerankRAGConfig
    from ragbench.retrievers.dense import DenseRetriever
    from ragbench.retrievers.reranker import CrossEncoderReranker
    return RerankRAG(DenseRetriever(embed_model, device=settings.get("device")),
                     CrossEncoderReranker(settings["reranker_model"], device=settings.get("reranker_device")), llm,
                     RerankRAGConfig(retrieve_top_k=int(settings["retrieve_top_k"]),
                                     rerank_top_k=int(settings["rerank_top_k"]), max_tokens=int(settings["max_tokens"])))



def build(benchmark, config, model, base_url, shared_corpus):
    from ragbench.llm.local_vllm import LocalVLLMClient
    from ragbench.methods.common.classic_rag import apply_long_answer_reader

    settings = dict(config.get("retrieval") or {})
    if config.get("reranker"):
        settings["reranker_model"] = config["reranker"]["model_name_or_path"]
    llm = LocalVLLMClient(model=model, base_url=base_url)
    method = build_method(llm, config["embedder"]["model_name_or_path"], settings)
    return apply_long_answer_reader(method, llm, benchmark, config)


def main(argv=None):
    from ragbench.data.benchmark import (BENCHMARK_CONFIGS, DOC_QA_BENCHMARKS,
                                         SHARED_CORPORA, load_benchmark_samples)
    from ragbench.methods.common.classic_rag import (
        configure, make_run_id, prepare_shared, select_model, write_run_metadata,
    )
    from ragbench.pipelines.run_method import run_method
    from scripts.runners._machine_config import load_config_yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--method", choices=("rerank_rag",), default="rerank_rag")
    parser.add_argument("--benchmark", choices=sorted(DOC_QA_BENCHMARKS), required=True)
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-base-url")
    parser.add_argument("--embed-model")
    parser.add_argument("--device")
    parser.add_argument("--reranker-device")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)

    config = load_config_yaml(args.config.resolve(), ROOT)
    dataset_path = args.dataset_config or ROOT / "configs" / "datasets" / BENCHMARK_CONFIGS[args.benchmark]
    dataset_payload = load_config_yaml(dataset_path, ROOT)
    model = args.llm_model or select_model(args.benchmark, config)
    base_url = args.llm_base_url or config["llm"]["base_url"]
    configure(config, args)
    msrs = config.get("msrs_story") or {}
    samples = load_benchmark_samples(
        args.benchmark, dataset_payload, args.n_samples, chunk_msrs=True,
        chunk_chars=int(msrs.get("chunk_chars", 1800)),
        chunk_overlap_chars=int(msrs.get("chunk_overlap_chars", 200)),
    )
    if not samples:
        raise ValueError(f"No samples loaded for {args.benchmark}")
    shared = args.benchmark in SHARED_CORPORA
    method = build(args.benchmark, config, model, base_url, shared)
    run_id = args.run_id or make_run_id("rerank_rag", args.benchmark, model, len(samples))
    output = Path(args.output_dir or config.get("output_dir") or ROOT / "results")
    print(f"Method=rerank_rag; benchmark={args.benchmark}; samples={len(samples)}; "
          f"scope={'shared' if shared else 'sample-local'}; model={model}; run_id={run_id}")
    run_method(method, samples, output, run_id, save_traces=True, judge_llm=None,
               prepare_shared=prepare_shared if shared else None,
               long_form_reference_policy='best_rouge_l' if args.benchmark == 'msrs_story' else None)
    if args.n_samples is not None:
        dataset_payload.setdefault("config", {})["n_samples"] = args.n_samples
    write_run_metadata(method_name="rerank_rag", benchmark=args.benchmark, config=config,
                       experiment_path=args.config.resolve(), dataset_path=dataset_path.resolve(),
                       dataset_payload=dataset_payload, samples=samples, model=model,
                       base_url=base_url, output=output, run_id=run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
