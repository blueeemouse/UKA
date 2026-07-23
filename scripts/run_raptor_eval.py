"""Run RAPTOR on HotpotQA, TriviaQA, or GraphRAG-Bench samples.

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

from ragbench.data.loaders.bamboogle import (
    DEFAULT_PARQUET as DEFAULT_BAMBOOGLE_PARQUET,
    load_bamboogle,
)
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.frames import (
    DEFAULT_ROOT as DEFAULT_FRAMES_ROOT,
    load_frames,
)
from ragbench.data.loaders.graphrag_bench import (
    DEFAULT_ROOT as DEFAULT_GRAPHRAG_BENCH_ROOT,
    load_graphrag_bench,
)
from ragbench.data.loaders.multihoprag import (
    DEFAULT_ROOT as DEFAULT_MULTIHOPRAG_ROOT,
    load_multihoprag,
)
from ragbench.data.loaders.two_wiki_multihop import (
    DEFAULT_ROOT as DEFAULT_2WIKI_ROOT,
    load_2wiki_multihop,
)
from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.metrics.em_f1 import aggregate, best_score

from raptor import RetrievalAugmentation, RetrievalAugmentationConfig
from raptor.EmbeddingModels import BaseEmbeddingModel
from raptor.QAModels import BaseQAModel
from raptor.SummarizationModels import BaseSummarizationModel


DEFAULTS = {
    "hotpotqa_parquet": "/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet",
    "triviaqa_parquet": "/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet",
    "bamboogle_parquet": str(DEFAULT_BAMBOOGLE_PARQUET),
    "graphrag_bench_root": str(DEFAULT_GRAPHRAG_BENCH_ROOT),
    "multihoprag_root": str(DEFAULT_MULTIHOPRAG_ROOT),
    "two_wiki_root": str(DEFAULT_2WIKI_ROOT),
    "frames_root": str(DEFAULT_FRAMES_ROOT),
    "frames_article_cache": str(DEFAULT_FRAMES_ROOT / "wiki_articles.jsonl"),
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
    parser.add_argument(
        "--dataset",
        choices=[
            "hotpotqa",
            "triviaqa",
            "bamboogle",
            "frames",
            "graphrag-bench-medical",
            "graphrag-bench-novel",
            "graphrag_bench_medical",
            "graphrag_bench_novel",
            "2wikimultihopqa",
            "2wiki",
            "two_wiki_multihopqa",
            "2wiki-multihopqa",
            "multihoprag",
        ],
        required=True,
    )
    parser.add_argument("--parquet", default=None)
    parser.add_argument("--graphrag-bench-root", default=DEFAULTS["graphrag_bench_root"])
    parser.add_argument("--multihoprag-root", default=DEFAULTS["multihoprag_root"])
    parser.add_argument("--two-wiki-root", default=DEFAULTS["two_wiki_root"])
    parser.add_argument("--split", default="dev", help="Dataset split for split-based benchmark loaders.")
    parser.add_argument("--frames-root", default=DEFAULTS["frames_root"])
    parser.add_argument("--frames-article-cache", default=DEFAULTS["frames_article_cache"])
    parser.add_argument("--skip-missing-articles", action="store_true")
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


def _graphrag_bench_subset(dataset: str) -> str | None:
    normalized = dataset.replace("_", "-")
    prefix = "graphrag-bench-"
    if normalized.startswith(prefix):
        return normalized[len(prefix) :]
    return None


def _is_2wiki(dataset: str) -> bool:
    return dataset.replace("_", "-") in {"2wikimultihopqa", "2wiki", "2wiki-multihopqa", "two-wiki-multihopqa"}


def _is_multihoprag(dataset: str) -> bool:
    return dataset.replace("_", "-") in {"multihoprag", "multihop-rag"}


def _load_samples(args: argparse.Namespace):
    n_samples = None if args.n < 0 else args.n
    subset = _graphrag_bench_subset(args.dataset)
    if subset is not None:
        return (
            load_graphrag_bench(
                args.graphrag_bench_root,
                subset=subset,
                n_samples=n_samples,
            ),
            str(Path(args.graphrag_bench_root) / "Datasets" / "Questions" / f"{subset}_questions.json"),
        )

    if _is_2wiki(args.dataset):
        return (
            load_2wiki_multihop(
                args.two_wiki_root,
                split=args.split,
                n_samples=n_samples,
            ),
            str(Path(args.two_wiki_root) / f"{args.split}.parquet"),
        )

    if args.dataset == "frames":
        return (
            load_frames(
                args.frames_root,
                n_samples=n_samples,
                article_cache=args.frames_article_cache,
                skip_missing_articles=args.skip_missing_articles,
            ),
            str(Path(args.frames_root) / "test.tsv"),
        )

    if _is_multihoprag(args.dataset):
        return (
            load_multihoprag(
                args.multihoprag_root,
                n_samples=n_samples,
            ),
            str(Path(args.multihoprag_root) / "MultiHopRAG.json"),
        )

    parquet = args.parquet
    if args.dataset == "bamboogle":
        parquet = parquet or DEFAULTS["bamboogle_parquet"]
        return load_bamboogle(parquet, n_samples=n_samples), parquet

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


def _metric_tokens(text: str) -> list[str]:
    import re

    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().split()


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def _long_form_scores(prediction: str, gold: str) -> dict[str, float]:
    pred_toks = _metric_tokens(prediction)
    gold_toks = _metric_tokens(gold)
    if not pred_toks or not gold_toks:
        value = float(pred_toks == gold_toks)
        return {
            "rouge_l": value,
            "token_precision": value,
            "token_recall": value,
            "pred_tokens": float(len(pred_toks)),
            "gold_tokens": float(len(gold_toks)),
        }

    lcs = _lcs_len(pred_toks, gold_toks)
    precision = lcs / len(pred_toks)
    recall = lcs / len(gold_toks)
    rouge_l = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
    return {
        "rouge_l": rouge_l,
        "token_precision": precision,
        "token_recall": recall,
        "pred_tokens": float(len(pred_toks)),
        "gold_tokens": float(len(gold_toks)),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _long_form_metrics_from_predictions(pred_path: Path) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[float]]] = {
        "overall": {
            "rouge_l": [],
            "token_precision": [],
            "token_recall": [],
            "pred_tokens": [],
            "gold_tokens": [],
        }
    }
    with pred_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            row = json.loads(line)
            golds = row.get("gold_answers") or [""]
            scores = _long_form_scores(row.get("prediction", ""), str(golds[0]))
            q_type = row.get("type") or "unknown"
            if q_type not in buckets:
                buckets[q_type] = {k: [] for k in buckets["overall"]}
            for key, value in scores.items():
                buckets["overall"][key].append(value)
                buckets[q_type][key].append(value)

    long_form = {
        bucket: {key: _mean(values) for key, values in bucket_scores.items()}
        for bucket, bucket_scores in buckets.items()
    }
    return {
        "long_form": long_form["overall"],
        "long_form_by_type": {
            bucket: values for bucket, values in long_form.items() if bucket != "overall"
        },
    }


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
    if _graphrag_bench_subset(args.dataset) is not None:
        metrics.update(_long_form_metrics_from_predictions(pred_path))
    metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== Metrics ===")
    print(json.dumps(metrics, indent=2))
    print(f"\nPredictions: {pred_path}")
    print(f"Metrics:     {metric_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
