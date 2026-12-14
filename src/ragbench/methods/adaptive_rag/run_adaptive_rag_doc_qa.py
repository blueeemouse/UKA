"""Method entry point for the shared document-QA runner."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

def build_method(llm, embed_model, settings):
    from ragbench.methods.adaptive_rag.adaptive_rag import AdaptiveRAG, AdaptiveRAGConfig
    from ragbench.retrievers.dense import DenseRetriever
    return AdaptiveRAG(DenseRetriever(embed_model, device=settings.get("device")), llm,
                       AdaptiveRAGConfig(top_k=int(settings["top_k"]),
                                         multi_step_max_steps=int(settings["multi_step_max_steps"]),
                                         max_tokens=int(settings["max_tokens"])))


def main():
    from scripts.run_rag import main as run_benchmark
    return run_benchmark(selected_method="adaptive_rag", method_builder=build_method)


if __name__ == "__main__":
    raise SystemExit(main())
