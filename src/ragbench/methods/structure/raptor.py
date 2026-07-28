"""RAPTOR adapter using the official third-party tree implementation."""

from __future__ import annotations

import os
import sys
import time
import types
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any

import numpy as np

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


DEFAULT_RAPTOR_SOURCE = str(Path(__file__).resolve().parents[4] / "third_party" / "raptor")
DEFAULT_NUMBA_CACHE = "/raid5/lhz/numba-cache"
DEFAULT_TIKTOKEN_CACHE = "/raid5/lhz/tiktoken-cache"

SUMMARY_SYSTEM = "You summarize evidence for question answering."
SUMMARY_TEMPLATE = (
    "Write a concise factual summary preserving names, dates, entities, and relationships.\n\n"
    "Context:\n{context}"
)
QA_SYSTEM = "Answer the question using only the provided context. Return the answer directly and keep it concise."
QA_TEMPLATE = "Context:\n{context}\n\nQuestion: {question}\nAnswer:"


@dataclass
class RAPTORConfig:
    method_name: str = "raptor"
    source_path: str = DEFAULT_RAPTOR_SOURCE
    numba_cache_dir: str | None = DEFAULT_NUMBA_CACHE
    tiktoken_cache_dir: str | None = DEFAULT_TIKTOKEN_CACHE
    hf_home: str | None = "/raid5/zhiyangli/model/huggingface-cache"
    top_k: int = 10
    retrieval_max_tokens: int = 3500
    answer_max_tokens: int = 128
    summary_max_tokens: int = 100
    tree_max_tokens: int = 150
    tree_num_layers: int = 5
    tree_threshold: float = 0.5
    collapse_tree: bool = True
    leaf_only: bool = False
    temperature: float = 0.0
    preselect_top_docs: int | None = None
    embedding_batch_size: int = 32
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, response: Any) -> None:
        self.prompt_tokens += int(getattr(response, "prompt_tokens", 0) or 0)
        self.completion_tokens += int(getattr(response, "completion_tokens", 0) or 0)

    def snapshot(self) -> tuple[int, int]:
        return self.prompt_tokens, self.completion_tokens

    def delta(self, before: tuple[int, int]) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens - before[0],
            "completion_tokens": self.completion_tokens - before[1],
        }


def _resolve_path(value: str | None, default: str) -> Path:
    path = Path(value or default)
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parents[4]
        path = project_root / path
    return path.resolve()


def _install_faiss_stub() -> None:
    try:
        __import__("faiss")
        return
    except ModuleNotFoundError:
        pass

    faiss_stub = types.ModuleType("faiss")

    class MissingFaiss:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("faiss is required when RAPTOR FaissRetriever is used")

    faiss_stub.IndexFlatIP = MissingFaiss
    faiss_stub.__spec__ = ModuleSpec("faiss", loader=None)
    sys.modules["faiss"] = faiss_stub


def _load_raptor_api(
    source_path: str,
    numba_cache_dir: str | None,
    tiktoken_cache_dir: str | None,
) -> dict[str, Any]:
    if numba_cache_dir:
        cache_path = _resolve_path(numba_cache_dir, DEFAULT_NUMBA_CACHE)
        cache_path.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(cache_path)
    if tiktoken_cache_dir:
        tiktoken_path = _resolve_path(tiktoken_cache_dir, DEFAULT_TIKTOKEN_CACHE)
        tiktoken_path.mkdir(parents=True, exist_ok=True)
        os.environ["TIKTOKEN_CACHE_DIR"] = str(tiktoken_path)

    source_root = _resolve_path(source_path, DEFAULT_RAPTOR_SOURCE)
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

    _install_faiss_stub()
    from raptor import (  # type: ignore[import-not-found]
        BaseEmbeddingModel,
        BaseQAModel,
        BaseSummarizationModel,
        RetrievalAugmentation,
        RetrievalAugmentationConfig,
    )

    return {
        "BaseEmbeddingModel": BaseEmbeddingModel,
        "BaseQAModel": BaseQAModel,
        "BaseSummarizationModel": BaseSummarizationModel,
        "RetrievalAugmentation": RetrievalAugmentation,
        "RetrievalAugmentationConfig": RetrievalAugmentationConfig,
        "source_root": str(source_root),
    }


def _encode_one(embedding_model: Any, text: str) -> np.ndarray:
    encoded = embedding_model.encode([text])
    array = np.asarray(encoded, dtype=np.float32)
    if array.ndim == 1:
        return array
    if array.ndim != 2 or array.shape[0] != 1:
        raise ValueError("RAPTOR embedding model must return one embedding for one text")
    return array[0]


def _selected_docs(
    sample: Sample,
    embedding_model: Any,
    top_n: int | None,
) -> tuple[list[Document], dict[str, Any]]:
    docs = list(sample.context_docs)
    if top_n is None or top_n <= 0:
        return docs, {"enabled": False, "reason": "disabled", "selected_doc_ids": [d.doc_id for d in docs]}
    if len(docs) <= top_n:
        return docs, {
            "enabled": True,
            "reason": "document_count_at_most_limit",
            "requested_top_docs": top_n,
            "selected_doc_ids": [d.doc_id for d in docs],
        }
    if not sample.question.strip():
        return docs, {
            "enabled": True,
            "reason": "sample_question_empty",
            "requested_top_docs": top_n,
            "selected_doc_ids": [d.doc_id for d in docs],
        }

    query_embedding = _encode_one(embedding_model, sample.question)
    doc_embeddings = np.asarray(
        [_encode_one(embedding_model, f"{doc.title}: {doc.text}" if doc.title else doc.text) for doc in docs],
        dtype=np.float32,
    )
    query_norm = np.linalg.norm(query_embedding) + 1e-12
    doc_norms = np.linalg.norm(doc_embeddings, axis=1) + 1e-12
    scores = (doc_embeddings @ query_embedding) / (doc_norms * query_norm)
    ranked = sorted(range(len(docs)), key=lambda index: (-float(scores[index]), index))
    selected_indices = sorted(ranked[:top_n])
    selected = [docs[index] for index in selected_indices]
    return selected, {
        "enabled": True,
        "reason": "sample_level_embedding_similarity",
        "requested_top_docs": top_n,
        "selected_doc_ids": [doc.doc_id for doc in selected],
        "selected_scores": {docs[index].doc_id: float(scores[index]) for index in selected_indices},
    }


def _sample_text(docs: list[Document]) -> str:
    parts: list[str] = []
    for doc in docs:
        text = str(doc.text).strip()
        if not text:
            continue
        title = f"{doc.title}: " if doc.title else ""
        parts.append(f"{title}{text}")
    return "\n\n".join(parts)


class RAPTOR(RAGMethod):
    """Sample-local RAPTOR tree with framework LLM and embedding adapters."""

    name = "raptor"
    requires_corpus_index = False

    def __init__(self, embedding_model: Any, answer_llm: LLMClient, config: RAPTORConfig | None = None):
        self.embedding_model = embedding_model
        self.answer_llm = answer_llm
        self.config = config or RAPTORConfig()
        self._ra: Any = None
        self._sample: Sample | None = None
        self._docs: list[Document] = []
        self._usage = _Usage()
        self._tree_usage = (0, 0)
        self._prepare_meta: dict[str, Any] = {}
        self._qa_model: Any = None

    def _build_wrappers(self, api: dict[str, Any]) -> tuple[Any, Any]:
        usage = self._usage
        llm = self.answer_llm
        BaseQAModel = api["BaseQAModel"]
        BaseSummarizationModel = api["BaseSummarizationModel"]
        BaseEmbeddingModel = api["BaseEmbeddingModel"]

        class FrameworkEmbeddingModel(BaseEmbeddingModel):
            def create_embedding(self, text: str) -> list[float]:
                return _encode_one(self_embedding_model, str(text)).tolist()

        class FrameworkSummarizationModel(BaseSummarizationModel):
            def __init__(self) -> None:
                self.last_prompt: str | None = None

            def summarize(self, context: str, max_tokens: int = 150) -> str:
                prompt = SUMMARY_TEMPLATE.format(context=context)
                self.last_prompt = prompt
                response = llm.complete(
                    prompt,
                    system=SUMMARY_SYSTEM,
                    max_tokens=max_tokens,
                    temperature=self_config.temperature,
                )
                usage.add(response)
                return response.text.strip()

        class FrameworkQAModel(BaseQAModel):
            def __init__(self) -> None:
                self.last_prompt: str | None = None
                self.last_response: str = ""

            def answer_question(
                self,
                context: str,
                question: str,
                max_tokens: int | None = None,
                stop_sequence: str | None = None,
            ) -> str:
                prompt = QA_TEMPLATE.format(context=context, question=question)
                self.last_prompt = prompt
                response = llm.complete(
                    prompt,
                    system=QA_SYSTEM,
                    max_tokens=self_config.answer_max_tokens,
                    temperature=self_config.temperature,
                    stop=[stop_sequence] if stop_sequence else None,
                )
                usage.add(response)
                self.last_response = response.text.strip()
                return self.last_response

        self_embedding_model = self.embedding_model
        self_config = self.config
        embedding = FrameworkEmbeddingModel()
        summarizer = FrameworkSummarizationModel()
        qa_model = FrameworkQAModel()
        # Keep the local aliases alive for the dynamically defined classes.
        _ = BaseEmbeddingModel
        return embedding, summarizer, qa_model

    def _make_config(self, api: dict[str, Any], embedding: Any, summarizer: Any, qa_model: Any) -> Any:
        config_class = api["RetrievalAugmentationConfig"]
        leaf_only = self.config.leaf_only
        return config_class(
            qa_model=qa_model,
            summarization_model=summarizer,
            embedding_model=embedding,
            tr_top_k=self.config.top_k,
            tr_num_layers=1 if leaf_only else None,
            tr_start_layer=0 if leaf_only else None,
            tb_top_k=self.config.top_k,
            tb_max_tokens=max(self.config.tree_max_tokens, 4096) if leaf_only else self.config.tree_max_tokens,
            tb_num_layers=1 if leaf_only else self.config.tree_num_layers,
            tb_threshold=self.config.tree_threshold,
            tb_summarization_length=self.config.summary_max_tokens,
        )

    def prepare_sample(self, sample: Sample) -> None:
        if not sample.context_docs:
            raise ValueError(f"RAPTOR requires context_docs for sample {sample.qid}")
        started = time.perf_counter()
        self._ra = None
        self._sample = sample
        self._usage = _Usage()
        docs, preselect_meta = _selected_docs(
            sample, self.embedding_model, self.config.preselect_top_docs
        )
        context_text = _sample_text(docs)
        if not context_text:
            raise ValueError(f"RAPTOR received empty context for sample {sample.qid}")

        api = _load_raptor_api(
            self.config.source_path,
            self.config.numba_cache_dir,
            self.config.tiktoken_cache_dir,
        )
        embedding, summarizer, qa_model = self._build_wrappers(api)
        ra_config = self._make_config(api, embedding, summarizer, qa_model)
        retrieval_augmentation = api["RetrievalAugmentation"](config=ra_config)
        retrieval_augmentation.add_documents(context_text)

        self._ra = retrieval_augmentation
        self._docs = docs
        self._qa_model = qa_model
        self._tree_usage = self._usage.snapshot()
        self._prepare_meta = {
            "sample_id": sample.sample_id or sample.qid,
            "context_doc_count": len(sample.context_docs),
            "tree_doc_count": len(docs),
            "tree_node_count": len(getattr(getattr(self._ra, "tree", None), "all_nodes", {}) or {}),
            "tree_num_layers": getattr(getattr(self._ra, "tree", None), "num_layers", None),
            "tree_build_latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "preselect_top_docs": self.config.preselect_top_docs,
            "preselection": preselect_meta,
            "source_path": api["source_root"],
            "collapse_tree": self.config.collapse_tree if not self.config.leaf_only else False,
            "leaf_only": self.config.leaf_only,
            "top_k": self.config.top_k,
            "retrieval_max_tokens": self.config.retrieval_max_tokens,
            "answer_max_tokens": self.config.answer_max_tokens,
            "summary_max_tokens": self.config.summary_max_tokens,
            "tree_max_tokens": self.config.tree_max_tokens,
        }

    def _node_source_ids(self, node: Any, memo: dict[int, list[str]]) -> list[str]:
        node_index = int(node.index)
        if node_index in memo:
            return memo[node_index]
        children = list(getattr(node, "children", set()) or [])
        if children:
            source_ids: list[str] = []
            tree = self._ra.tree
            for child_index in children:
                child = tree.all_nodes.get(child_index)
                if child is not None:
                    source_ids.extend(self._node_source_ids(child, memo))
            result = list(dict.fromkeys(source_ids))
        else:
            node_text = str(getattr(node, "text", ""))
            result = []
            for doc in self._docs:
                title_marker = f"{doc.title}:" if doc.title else ""
                doc_fragment = str(doc.text).strip()[:80]
                if (title_marker and title_marker in node_text) or (doc_fragment and doc_fragment in node_text):
                    result.append(doc.doc_id)
        memo[node_index] = result
        return result

    def _retrieved_documents(self, layer_information: Any) -> list[Document]:
        tree = getattr(self._ra, "tree", None)
        all_nodes = getattr(tree, "all_nodes", {}) if tree is not None else {}
        memo: dict[int, list[str]] = {}
        retrieved: list[Document] = []
        for item in layer_information or []:
            try:
                node_index = int(item["node_index"])
            except (KeyError, TypeError, ValueError):
                continue
            node = all_nodes.get(node_index)
            if node is None:
                continue
            layer = item.get("layer_number")
            source_ids = self._node_source_ids(node, memo)
            retrieved.append(
                Document(
                    doc_id=f"raptor:node:{node_index}",
                    title=f"RAPTOR layer {layer} node {node_index}",
                    text=str(getattr(node, "text", "")),
                    metadata={
                        "raptor_node_index": node_index,
                        "layer_number": layer,
                        "source_doc_ids": source_ids,
                        "provenance": "approximate_tree_node_mapping",
                    },
                )
            )
        return retrieved

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self._ra is None or self._sample is None:
            raise RuntimeError("RAPTOR prepare_sample must be called before answer")
        started = time.perf_counter()
        before_answer = self._usage.snapshot()
        prediction, layer_information = self._ra.answer_question(
            question=query.question,
            top_k=self.config.top_k,
            max_tokens=self.config.retrieval_max_tokens,
            collapse_tree=self.config.collapse_tree if not self.config.leaf_only else False,
            return_layer_information=True,
        )
        answer_usage = self._usage.delta(before_answer)
        total_usage = {
            "prompt_tokens": self._usage.prompt_tokens,
            "completion_tokens": self._usage.completion_tokens,
        }
        answer_text = str(prediction or "").strip()
        retrieved_docs = self._retrieved_documents(layer_information)
        qa_prompt = getattr(self._qa_model, "last_prompt", None)
        trace = Trace(
            retrieved_docs=retrieved_docs,
            prompt=qa_prompt,
            raw_completion=answer_text,
            token_usage=answer_usage,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            extra={
                **self._prepare_meta,
                "answer_usage": answer_usage,
                "tree_build_usage": {
                    "prompt_tokens": self._tree_usage[0],
                    "completion_tokens": self._tree_usage[1],
                },
                "cumulative_usage": total_usage,
                "layer_information": layer_information,
                "retrieved_node_count": len(retrieved_docs),
                "query_qid": query.qid,
            },
        )
        return Answer(text=answer_text), trace
