"""Method entry point for the shared document-QA runner."""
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


def main():
    from scripts.run_rag import main as run_benchmark
    return run_benchmark(selected_method="rerank_rag", method_builder=build_method)


if __name__ == "__main__":
    raise SystemExit(main())
