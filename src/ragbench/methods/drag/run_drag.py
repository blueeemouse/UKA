"""DRAG construction and entry point."""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


class E5Remote:
    """Use the embedding service with a bounded corpus cache."""

    def __init__(self, *args, endpoint):
        self.endpoint = endpoint
        self.cache = {}
        self.calls = []

    def _embed(self, texts, *, query, cache=False):
        import numpy as np

        payload = json.dumps({"kind": "e5", "texts": texts, "is_query": query, "cache": cache}).encode()
        request = urllib.request.Request(self.endpoint, payload, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=1800) as response:
            result = json.load(response)
        return (np.load(result["path"], mmap_mode="r") if "path" in result
                else np.asarray(result["embeddings"], dtype=np.float32))

    def prepare(self, docs):
        self.docs = docs
        self.contents = [(doc.title or doc.doc_id) + "\n" + doc.text for doc in docs]
        if not self.contents:
            raise ValueError("DRAG received an empty sample corpus")
        digest = hashlib.sha256("\n".join(self.contents).encode()).hexdigest()
        if digest not in self.cache:
            self.cache[digest] = self._embed(self.contents, query=False, cache=True)
        self.embeddings = self.cache[digest]
        if len(self.cache) > 12:
            self.cache = {digest: self.embeddings}
        self.calls = []

    def search(self, query):
        import numpy as np

        scores = (self._embed([query], query=True) @ self.embeddings.T)[0]
        indices = np.argsort(-scores, kind="stable")[:3]
        results = [{"id": self.docs[i].doc_id, "contents": self.contents[i],
                    "score": float(scores[i])} for i in indices]
        self.calls.append({"query": query, "results": results})
        return results


def build(benchmark, config, model, base_url, shared_corpus):
    import ragbench.methods.drag.method as drag_module

    settings = config["drag"]

    class ConfiguredE5Remote(E5Remote):
        def __init__(self, *args):
            super().__init__(*args, endpoint=settings["embedding_url"])

    drag_module.LocalE5Retriever = ConfiguredE5Remote
    method = drag_module.OfficialDRAG(
        settings["repo"], base_url, model, settings["embedding_model"],
        max_query_debate_rounds=int(settings["max_query_debate_rounds"]),
        max_answer_debate_rounds=int(settings["max_answer_debate_rounds"]),
        tokenizer_model=settings.get("tokenizer_model"),
    )
    method.provenance.update(retrieval_device="E5 remote embedding service",
                             retrieval_scope="shared/question-local/conversation-local by dataset manifest")
    return method


def select_model(benchmark, config):
    return config["llm"]["hotpotqa_model" if benchmark == "hotpotqa" else "model"]


def prepare(method, benchmark, model):
    if benchmark != "msrs_story":
        return
    original_answer = method.answer
    summary_system = (
        "Write a coherent, evidence-grounded summary answering the question. "
        "Include relevant details from the supplied sources. Do not force a "
        "short entity answer. Do not invent facts. Return only the answer, "
        "without source identifiers."
    )

    def answer_with_story_summary(query):
        answer, trace = original_answer(query)
        context = "\n\n".join(
            f"{doc.title or doc.doc_id}\n{doc.text}" for doc in trace.retrieved_docs
        )
        response = method.generator.client.chat.completions.create(
            model=model, messages=[
                {"role": "system", "content": summary_system},
                {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {query.question}"},
            ], max_tokens=1024, temperature=0, seed=2024,
        )
        final_text = response.choices[0].message.content or ""
        trace.extra["method_raw_answer"] = answer.text
        trace.extra["summary_readout"] = {
            "output": final_text, "usage": response.usage.model_dump(),
            "finish_reason": response.choices[0].finish_reason,
        }
        trace.token_usage["prompt_tokens"] = int(trace.token_usage.get("prompt_tokens", 0)) + response.usage.prompt_tokens
        trace.token_usage["completion_tokens"] = int(trace.token_usage.get("completion_tokens", 0)) + response.usage.completion_tokens
        return type(answer)(final_text), trace

    method.answer = answer_with_story_summary


def main(argv=None):
    from scripts._benchmark_runner import main as run_benchmark
    return run_benchmark("drag", build, select_model=select_model, prepare=prepare, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
