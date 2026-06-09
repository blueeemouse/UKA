"""Run RAPTOR on HotpotQA or TriviaQA samples.

This script is a thin benchmark driver around the reference RAPTOR code in
`/raid5/zhiyangli/CompareMethod/raptor`. It does not implement RAPTOR logic;
tree construction, retrieval, and answering are delegated to the RAPTOR
package.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
RAPTOR_ROOT = Path("/raid5/zhiyangli/CompareMethod/raptor")
for path in (SRC, RAPTOR_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# The reference RAPTOR package imports `umap` at module import time. For these
# per-question HotpotQA/TriviaQA contexts we keep chunks large enough that the
# cluster builder stops before UMAP is called; this shim only satisfies import
# when umap-learn is not installed.
if "umap" not in sys.modules:
    try:
        __import__("umap")
    except Exception:
        umap_stub = types.ModuleType("umap")

        class _MissingUMAP:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("umap-learn is required when RAPTOR clustering is triggered")

        umap_stub.UMAP = _MissingUMAP
        sys.modules["umap"] = umap_stub

if "tiktoken" not in sys.modules:
    tiktoken_stub = types.ModuleType("tiktoken")

    class _SimpleEncoding:
        def encode(self, text, *args, **kwargs):
            return str(text).split()

    def _get_encoding(name):
        return _SimpleEncoding()

    tiktoken_stub.get_encoding = _get_encoding
    sys.modules["tiktoken"] = tiktoken_stub

if "faiss" not in sys.modules:
    try:
        __import__("faiss")
    except ModuleNotFoundError:
        faiss_stub = types.ModuleType("faiss")

        class _MissingFaiss:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("faiss is required when RAPTOR FaissRetriever is used")

        faiss_stub.IndexFlatIP = _MissingFaiss
        sys.modules["faiss"] = faiss_stub

from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.metrics.em_f1 import aggregate, best_score

from raptor import RetrievalAugmentation, RetrievalAugmentationConfig
from raptor.EmbeddingModels import BaseEmbeddingModel
from raptor.QAModels import BaseQAModel
from raptor.SummarizationModels import BaseSummarizationModel


DEFAULTS = {
    "hotpotqa_parquet": "/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet",
    "triviaqa_parquet": "/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet",
    "embed_model": "/raid5/zhiyangli/model/all-MiniLM-L6-v2",
    "llm_base_url": "http://localhost:8001/v1",
    "llm_model": "/raid5/zhiyangli/model/Qwen2.5-7B-Instruct",
    "output_dir": "/raid5/zhiyangli/LLM-KnowledgeArena-Results",
    "n": 1000,
    "top_k": 5,
    "max_tokens": 3500,
    "answer_max_tokens": 128,
    "summary_max_tokens": 100,
    "tree_max_tokens": 150,
    "tree_num_layers": 5,
    "max_search_results": 10,
}


class UsageCounter:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def add(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)


class LocalQwenSummarizer(BaseSummarizationModel):
    def __init__(self, client: OpenAI, model: str, usage: UsageCounter) -> None:
        self.client = client
        self.model = model
        self.usage = usage

    def summarize(self, context, max_tokens=150):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You summarize evidence for question answering."},
                {
                    "role": "user",
                    "content": (
                        "Write a concise factual summary preserving names, dates, "
                        f"entities, and relationships.\n\nContext:\n{context}"
                    ),
                },
            ],
            temperature=0,
            max_tokens=max_tokens,
        )
        self.usage.add(response)
        return response.choices[0].message.content.strip()


class LocalQwenQA(BaseQAModel):
    def __init__(self, client: OpenAI, model: str, usage: UsageCounter, max_tokens: int) -> None:
        self.client = client
        self.model = model
        self.usage = usage
        self.max_tokens = max_tokens

    def answer_question(self, context, question):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the question using only the provided context. "
                        "Return the answer directly and keep it concise."
                    ),
                },
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"},
            ],
            temperature=0,
            max_tokens=self.max_tokens,
        )
        self.usage.add(response)
        return response.choices[0].message.content.strip()


class LocalSentenceTransformerEmbedding(BaseEmbeddingModel):
    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.model = SentenceTransformer(model_name, device=device)
        self._cache: dict[str, np.ndarray] = {}

    def create_embedding(self, text):
        text = str(text)
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        embedding = self.model.encode(text, normalize_embeddings=False)
        arr = np.asarray(embedding, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        elif arr.size:
            arr[0] = 1.0
        self._cache[text] = arr
        return arr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["hotpotqa", "triviaqa"], required=True)
    parser.add_argument("--parquet", default=None)
    parser.add_argument("--n", type=int, default=DEFAULTS["n"])
    parser.add_argument("--max-search-results", type=int, default=DEFAULTS["max_search_results"])
    parser.add_argument("--embed-model", default=DEFAULTS["embed_model"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--llm-base-url", default=DEFAULTS["llm_base_url"])
    parser.add_argument("--llm-model", default=DEFAULTS["llm_model"])
    parser.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    parser.add_argument("--top-k", type=int, default=DEFAULTS["top_k"])
    parser.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    parser.add_argument("--answer-max-tokens", type=int, default=DEFAULTS["answer_max_tokens"])
    parser.add_argument("--summary-max-tokens", type=int, default=DEFAULTS["summary_max_tokens"])
    parser.add_argument("--tree-max-tokens", type=int, default=DEFAULTS["tree_max_tokens"])
    parser.add_argument("--tree-num-layers", type=int, default=DEFAULTS["tree_num_layers"])
    parser.add_argument(
        "--preselect-top-docs",
        type=int,
        default=None,
        help=(
            "Before building the RAPTOR tree for a sample, keep only the top-N "
            "context documents by embedding similarity to the question."
        ),
    )
    parser.add_argument(
        "--leaf-only",
        action="store_true",
        help=(
            "Disable RAPTOR summary layers by using very large leaf chunks and "
            "retrieving only leaf nodes. Useful for short single-hop datasets."
        ),
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-traces", action="store_true")
    return parser.parse_args()


def _load_samples(args: argparse.Namespace):
    n_samples = None if args.n < 0 else args.n
    parquet = args.parquet
    if parquet is None:
        parquet = (
            DEFAULTS["hotpotqa_parquet"]
            if args.dataset == "hotpotqa"
            else DEFAULTS["triviaqa_parquet"]
        )
    if args.dataset == "hotpotqa":
        return load_hotpotqa(parquet, n_samples=n_samples), parquet
    return (
        load_triviaqa(
            parquet,
            n_samples=n_samples,
            max_search_results=args.max_search_results,
        ),
        parquet,
    )


def _select_context_docs(sample, embedding_model: LocalSentenceTransformerEmbedding, top_n: int | None):
    docs = list(sample.context_docs)
    if top_n is None or top_n <= 0 or len(docs) <= top_n:
        return docs
    q_emb = embedding_model.create_embedding(sample.question)
    scored = []
    for i, doc in enumerate(docs):
        title = f"{doc.title}: " if doc.title else ""
        d_emb = embedding_model.create_embedding(f"{title}{doc.text}")
        scored.append((float(np.dot(q_emb, d_emb)), i, doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    selected = sorted(scored[:top_n], key=lambda item: item[1])
    return [doc for _, _, doc in selected]


def _sample_text(sample, docs=None) -> str:
    parts = []
    for doc in (docs if docs is not None else sample.context_docs):
        title = f"{doc.title}: " if doc.title else ""
        text = str(doc.text).strip()
        if text:
            parts.append(f"{title}{text}")
    return "\n\n".join(parts)


def _write_jsonl_record(handle, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def main() -> int:
    args = parse_args()
    logging.getLogger().setLevel(logging.WARNING)

    print(f"[1/4] Loading {args.dataset} samples (n={args.n})")
    samples, parquet = _load_samples(args)
    print(f"      parquet={parquet}")
    print(f"      loaded {len(samples)} samples")

    print(f"[2/4] Loading embedding model: {args.embed_model}")
    embedding_model = LocalSentenceTransformerEmbedding(args.embed_model, device=args.device)

    print(f"[3/4] Connecting LLM at {args.llm_base_url} (model={args.llm_model})")
    client = OpenAI(api_key="EMPTY", base_url=args.llm_base_url)
    usage = UsageCounter()
    summarizer = LocalQwenSummarizer(client, args.llm_model, usage)
    qa_model = LocalQwenQA(client, args.llm_model, usage, args.answer_max_tokens)

    config = RetrievalAugmentationConfig(
        qa_model=qa_model,
        summarization_model=summarizer,
        embedding_model=embedding_model,
        tr_top_k=args.top_k,
        tr_num_layers=1 if args.leaf_only else None,
        tr_start_layer=0 if args.leaf_only else None,
        tb_top_k=args.top_k,
        tb_max_tokens=max(args.tree_max_tokens, 4096) if args.leaf_only else args.tree_max_tokens,
        tb_num_layers=1 if args.leaf_only else args.tree_num_layers,
        tb_summarization_length=args.summary_max_tokens,
    )

    run_id = args.run_id or (
        f"raptor__{args.dataset}__qwen25-7b-instruct__n{len(samples)}__"
        f"top{args.top_k}__{dt.datetime.now().strftime('%Y%m%d-%H%M')}"
    )
    print(f"[4/4] Running RAPTOR -> run_id={run_id}")

    output_dir = Path(args.output_dir)
    pred_dir = output_dir / "predictions"
    metric_dir = output_dir / "metrics"
    trace_dir = output_dir / "traces"
    for directory in (pred_dir, metric_dir, trace_dir):
        directory.mkdir(parents=True, exist_ok=True)

    pred_path = pred_dir / f"{run_id}.jsonl"
    trace_path = trace_dir / f"{run_id}.jsonl"
    metric_path = metric_dir / f"{run_id}.json"

    em_list: list[float] = []
    f1_list: list[float] = []
    latencies: list[float] = []

    t0 = time.perf_counter()
    with pred_path.open("w") as fpred, trace_path.open("w") as ftrace:
        for sample in tqdm(samples, desc=run_id):
            question = sample.question
            start_prompt_tokens = usage.prompt_tokens
            start_completion_tokens = usage.completion_tokens
            item_t0 = time.perf_counter()
            error = None
            prediction = ""
            layer_information = None
            selected_docs = _select_context_docs(
                sample, embedding_model, args.preselect_top_docs
            )
            try:
                ra = RetrievalAugmentation(config=config)
                context_text = _sample_text(sample, selected_docs)
                ra.add_documents(context_text)
                prediction, layer_information = ra.answer_question(
                    question=question,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    collapse_tree=not args.leaf_only,
                    return_layer_information=True,
                )
            except Exception as exc:
                error = repr(exc)
            latency_ms = (time.perf_counter() - item_t0) * 1000
            latencies.append(latency_ms)

            em, f1 = best_score(prediction, sample.answers)
            em_list.append(em)
            f1_list.append(f1)

            token_usage = {
                "prompt_tokens": usage.prompt_tokens - start_prompt_tokens,
                "completion_tokens": usage.completion_tokens - start_completion_tokens,
            }
            _write_jsonl_record(
                fpred,
                {
                    "qid": sample.qid,
                    "question": question,
                    "gold_answers": sample.answers,
                    "prediction": prediction,
                    "em": em,
                    "f1": f1,
                    "level": sample.metadata.get("level"),
                    "type": sample.metadata.get("type"),
                    "error": error,
                },
            )
            if not args.no_traces:
                _write_jsonl_record(
                    ftrace,
                    {
                        "qid": sample.qid,
                        "context_doc_count": len(sample.context_docs),
                        "selected_context_doc_count": len(selected_docs),
                        "preselect_top_docs": args.preselect_top_docs,
                        "token_usage": token_usage,
                        "latency_ms": latency_ms,
                        "leaf_only": args.leaf_only,
                        "layer_information": str(layer_information)[:2000],
                        "error": error,
                    },
                )

    wall_s = time.perf_counter() - t0
    metrics = aggregate(em_list, f1_list)
    metrics.update(
        {
            "wall_clock_s": wall_s,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "prompt_tokens_total": usage.prompt_tokens,
            "completion_tokens_total": usage.completion_tokens,
            "run_id": run_id,
        }
    )
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== Metrics ===")
    print(json.dumps(metrics, indent=2))
    print(f"\nPredictions: {pred_path}")
    print(f"Metrics:     {metric_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
