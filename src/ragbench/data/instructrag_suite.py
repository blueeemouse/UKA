"""Dataset preparation for the InstructRAG controlled-retrieval experiments.

Based on the 2026-09-18 agentic suite and 2026-09-12 shared7b loader.
The caller supplies dataset locations explicitly; results are never used as input.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

COUNTS = {
    "nq-rear": 1000, "hotpotqa": 1000, "graphrag-bench-medical": 1000,
    "graphrag-bench-novel": 1000, "2wikimultihopqa": 1000,
    "msrs-story": 260, "locomo": 1540, "mab-lme": 300,
}
SCOPES = {
    name: ("question-local" if name in {"hotpotqa", "2wikimultihopqa"}
           else "conversation-local" if name in {"locomo", "mab-lme"}
           else "shared") for name in COUNTS
}


def load(dataset: str, paths: dict[str, str], n_samples: int | None = None):
    """Load a suite dataset and attach stable corpus hashes and scope.

    With ``n_samples=None``, require the original complete benchmark counts.
    Partial runs retain original row IDs and can be used for smoke tests.
    """
    if dataset not in COUNTS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    def path(key):
        if not paths.get(key):
            raise ValueError(f"Missing dataset path '{key}' in InstructRAG config")
        return Path(paths[key]).expanduser()

    limit = COUNTS[dataset] if n_samples is None else min(n_samples, COUNTS[dataset])
    if limit < 1:
        raise ValueError("n_samples must be positive")
    if dataset == "locomo":
        from ragbench.data.loaders.locomo_flat import load_locomo
        samples = load_locomo(path("locomo"), n_samples=limit)
    elif dataset == "mab-lme":
        from ragbench.data.loaders.memoryagentbench_longmemeval_s_flat import load_memoryagentbench_longmemeval_s
        samples = load_memoryagentbench_longmemeval_s(path("mab_lme"), n_samples=limit)
    elif dataset == "nq-rear":
        from ragbench.data.loaders.nq_rear import load_nq_rear
        samples = load_nq_rear(path("nq_questions"), path("nq_corpus"), n_samples=limit)
    elif dataset == "hotpotqa":
        from ragbench.data.loaders.hotpotqa import load_hotpotqa
        samples = load_hotpotqa(path("hotpotqa"), n_samples=limit)
    elif dataset == "2wikimultihopqa":
        from ragbench.data.loaders.two_wiki_multihop import load_2wiki_multihop
        samples = load_2wiki_multihop(root=path("twowiki_root"), split="dev", n_samples=limit)
    elif dataset.startswith("graphrag-bench-"):
        from ragbench.data.loaders.graphrag_bench import load_graphrag_bench
        samples = load_graphrag_bench(root=path("graphrag_root"), subset=dataset.split("-")[-1], n_samples=limit)
    else:
        from ragbench.data.loaders.graphrag_bench import _chunk_text
        from ragbench.data.loaders.msrs import load_msrs_story
        samples = load_msrs_story(path("msrs_root"), split="test", n_samples=limit)
        if samples:
            corpus = []
            for doc in samples[0].context_docs:
                corpus.extend(_chunk_text(doc.text, doc_prefix=doc.doc_id, title=doc.title,
                                          max_chars=1800, overlap_chars=200))
            for sample in samples:
                sample.context_docs = corpus
    if n_samples is None and len(samples) != COUNTS[dataset]:
        raise ValueError(f"{dataset}: expected {COUNTS[dataset]} samples, got {len(samples)}")
    if len({sample.qid for sample in samples}) != len(samples):
        raise ValueError(f"{dataset}: duplicate question IDs")
    if dataset not in {"locomo", "mab-lme"}:
        for i, sample in enumerate(samples):
            sample.metadata.update(source_qid=sample.qid, eval_row=i)
            sample.qid = f"{dataset}:{i:04d}:{sample.qid}"
    hashes = {}
    for sample in samples:
        key = id(sample.context_docs)
        if key not in hashes:
            docs = [(d.doc_id, d.title, d.text) for d in sample.context_docs]
            hashes[key] = hashlib.sha256(json.dumps(docs, ensure_ascii=False).encode()).hexdigest()
        sample.metadata.update(corpus_hash=hashes[key], corpus_scope=SCOPES[dataset])
    return samples
