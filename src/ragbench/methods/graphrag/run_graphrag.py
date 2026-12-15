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
    from scripts._benchmark_runner import main as run_benchmark
    return run_benchmark("graphrag", build, shared_mode="global", argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
