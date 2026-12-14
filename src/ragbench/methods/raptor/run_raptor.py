"""RAPTOR construction and entry point."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def build(benchmark, config, model, base_url, shared_corpus):
    from ragbench.llm.local_vllm import LocalVLLMClient
    from ragbench.methods.raptor.raptor_qa_adapter import RAPTORCachedQA, RAPTORCachedQAConfig
    from ragbench.retrievers.dense import DenseRetriever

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
    from scripts._benchmark_runner import main as run_benchmark
    return run_benchmark("raptor", build, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
