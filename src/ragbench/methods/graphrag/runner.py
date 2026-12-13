"""Microsoft GraphRAG construction and entry point."""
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
    settings.update(dataset_name=benchmark, run_id=f"advanced-{benchmark}",
                    graphrag_llm_model=model, graphrag_llm_base_url=base_url,
                    embedding_model=config["embedding"]["model_name_or_path"])
    return MicrosoftGraphRAG(answer_llm=LocalVLLMClient(model=model, base_url=base_url),
                             config=GraphRAGConfig(**settings))


def main(argv=None):
    from scripts._benchmark_runner import main as run_benchmark
    return run_benchmark("graphrag", build, shared_mode="global", argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
