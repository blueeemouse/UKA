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
    from scripts._benchmark_runner import main as run_benchmark
    return run_benchmark("rat", build, select_model=lambda benchmark, config: config["llm"]["rat_model"],
                         prepare=prepare, shared_mode="prepare_once", argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
