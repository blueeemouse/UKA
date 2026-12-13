"""RAT construction and entry point."""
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


def main(argv=None):
    from scripts._benchmark_runner import main as run_benchmark
    return run_benchmark("rat", build, select_model=lambda benchmark, config: config["llm"]["rat_model"],
                         shared_mode="prepare_once", argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
