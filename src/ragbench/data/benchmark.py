"""Load benchmark samples from an already resolved dataset configuration."""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from ragbench.core.types import Sample


BENCHMARK_CONFIGS = {
    "hotpotqa": "hotpotqa.yaml", "nq_rear": "nq_rear.yaml",
    "twowikimultihopqa": "twowikimultihopqa.yaml",
    "graphrag_bench_medical": "graphrag_bench_medical.yaml",
    "graphrag_bench_novel": "graphrag_bench_novel.yaml",
    "msrs_story": "msrs_story.yaml", "locomo": "locomo.yaml", "mab_lme": "mab_lme.yaml",
}
SHARED_CORPORA = frozenset({"nq_rear", "msrs_story", "graphrag_bench_medical", "graphrag_bench_novel"})
DOC_QA_BENCHMARKS = frozenset(BENCHMARK_CONFIGS) - {"locomo", "mab_lme"}


def load_benchmark_samples(benchmark: str, payload: dict[str, Any], n_samples: int | None, *,
                           dataset_overrides: dict[str, Any] | None = None,
                           question_level: bool = False, chunk_msrs: bool = False,
                           chunk_chars: int = 1800,
                           chunk_overlap_chars: int = 200) -> list[Sample]:
    settings = dict(payload.get("config") or {})
    settings.update(dataset_overrides or {})
    if n_samples is not None and not (question_level and benchmark in {"locomo", "mab_lme"}):
        settings["n_samples"] = n_samples
    if benchmark in {"locomo", "mab_lme"}:
        from ragbench.data.conversation_dataset import load_conversation_samples

        samples = load_conversation_samples(payload, settings)
        if question_level:
            if benchmark == "locomo":
                from ragbench.data.loaders.locomo import flatten_locomo_questions
                return flatten_locomo_questions(samples, n_samples=n_samples)
            from ragbench.data.loaders.memoryagentbench_longmemeval_s import flatten_mab_lme_questions
            return flatten_mab_lme_questions(samples, n_samples=n_samples)
        return samples
    loader_name = settings.pop("loader", None) or payload.get("loader")
    settings.pop("corpus_scope", None)
    loaders = {
        "hotpotqa": ("ragbench.data.loaders.hotpotqa", "load_hotpotqa"),
        "nq_rear": ("ragbench.data.loaders.nq_rear", "load_nq_rear"),
        "graphrag_bench": ("ragbench.data.loaders.graphrag_bench", "load_graphrag_bench"),
        "twowiki": ("ragbench.data.loaders.twowiki", "load_2wiki_multihop"),
        "msrs_story": ("ragbench.data.loaders.msrs", "load_msrs_story"),
    }
    module_name, function_name = loaders[loader_name]
    loader = getattr(importlib.import_module(module_name), function_name)
    if loader_name == "hotpotqa":
        path = settings.pop("path")
        settings.pop("split", None)
        return list(loader(path, **settings))
    if loader_name == "twowiki":
        path = Path(settings.pop("path"))
        return list(loader(path.parent, split=settings.pop("split", path.stem), **settings))
    if loader_name == "nq_rear":
        path = settings.pop("path")
        return list(loader(path, **settings))
    if loader_name == "graphrag_bench":
        settings["max_chars"] = settings.pop("chunk_chars", 1800)
        settings["overlap_chars"] = settings.pop("chunk_overlap_chars", 200)
    if loader_name == "msrs_story":
        settings.pop("answer_prompt_profile", None)
        settings.pop("answer_max_tokens", None)
        chunk_chars = int(settings.pop("chunk_chars", chunk_chars))
        chunk_overlap_chars = int(settings.pop("chunk_overlap_chars", chunk_overlap_chars))
        samples = list(loader(**settings))
        if chunk_msrs and samples:
            from ragbench.data.loaders.graphrag_bench import _chunk_text
            corpus = []
            for doc in samples[0].context_docs:
                corpus.extend(_chunk_text(doc.text, doc_prefix=doc.doc_id, title=doc.title,
                                          max_chars=chunk_chars, overlap_chars=chunk_overlap_chars))
            for sample in samples:
                sample.context_docs = corpus
        return samples
    return list(loader(**settings))
