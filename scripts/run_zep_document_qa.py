"""Run the isolated Zep/Graphiti Document-QA adapter."""
from __future__ import annotations
import argparse, asyncio, datetime as dt, importlib, json, re, sys
from dataclasses import replace
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.frames import load_frames
from ragbench.data.loaders.graphrag_bench import load_graphrag_bench
from ragbench.data.loaders.multihoprag import load_multihoprag
from ragbench.data.loaders.natural_questions import load_natural_questions, load_nq_open, load_nq_rear
from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.data.loaders.twowiki import load_twowiki
from ragbench.core.types import Sample

def load(path):
    with Path(path).open() as f: return yaml.safe_load(f)
def ref(section):
    p = Path(section["ref"]); data = load(p if p.is_absolute() else ROOT / p)
    data["config"] = {**(data.get("config") or {}), **(section.get("overrides") or {})}; return data
def safe(text): return re.sub(r"[^a-zA-Z0-9_.-]", "_", text)[:250]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--n-samples",type=int)
    ap.add_argument("--output-dir")
    ap.add_argument("--llm-base-url")
    ap.add_argument(
        "--max-corpus-docs",
        type=int,
        help="Smoke-only cap on shared corpus chunks; omitted for the full corpus.",
    )
    ap.add_argument(
        "--scope",
        choices=["sample", "subset", "shared"],
        default=None,
        help="NQ-Open/NQ-REAR default to shared; other datasets default to sample.",
    )
    args=ap.parse_args()
    exp=load(args.config); method=ref(exp["method"]); dataset=ref(exp["dataset"]); llm=ref(exp["llm"])
    cfg=dict(method["config"]); dcfg=dict(dataset["config"])
    if args.n_samples is not None: dcfg["n_samples"]=args.n_samples
    if args.max_corpus_docs is not None and dcfg.get("loader") in {"nq_open", "nq_rear"}:
        dcfg["corpus_max_docs"] = args.max_corpus_docs
    if args.llm_base_url: cfg["memory_llm_base_url"]=args.llm_base_url; llm["config"]["base_url"]=args.llm_base_url
    if dcfg["loader"] == "hotpotqa":
        samples = load_hotpotqa(dcfg["path"], n_samples=dcfg.get("n_samples"))
    elif dcfg["loader"] == "triviaqa":
        samples = load_triviaqa(
            dcfg["path"],
            n_samples=dcfg.get("n_samples"),
            max_search_results=int(dcfg.get("max_search_results", 10)),
        )
    elif dcfg["loader"] == "twowiki":
        samples = load_twowiki(dcfg["path"], n_samples=dcfg.get("n_samples"))
    elif dcfg["loader"] == "frames":
        samples = load_frames(
            dcfg["root"],
            split=str(dcfg.get("split", "test")),
            n_samples=dcfg.get("n_samples"),
            article_cache=dcfg.get("article_cache"),
            skip_missing_articles=bool(dcfg.get("skip_missing_articles", False)),
        )
    elif dcfg["loader"] == "graphrag_bench":
        samples = load_graphrag_bench(
            dcfg["root"],
            subset=str(dcfg["subset"]),
            n_samples=dcfg.get("n_samples"),
            max_chars=int(dcfg.get("chunk_chars", 1800)),
            overlap_chars=int(dcfg.get("chunk_overlap_chars", 200)),
        )
    elif dcfg["loader"] == "multihoprag":
        samples = load_multihoprag(
            dcfg["root"],
            n_samples=dcfg.get("n_samples"),
            max_chars=int(dcfg.get("chunk_chars", 1800)),
            overlap_chars=int(dcfg.get("chunk_overlap_chars", 200)),
            attach_corpus=True,
        )
    elif dcfg["loader"] == "nq_html":
        samples = load_natural_questions(
            dcfg["path"],
            n_samples=dcfg.get("n_samples"),
            skip_empty=bool(dcfg.get("skip_empty", True)),
        )
    elif dcfg["loader"] == "nq_open":
        samples = load_nq_open(
            dcfg["path"],
            dcfg["corpus_path"],
            n_samples=dcfg.get("n_samples"),
            skip_empty=bool(dcfg.get("skip_empty", True)),
            corpus_format=str(dcfg.get("corpus_format", "auto")),
            corpus_max_docs=dcfg.get("corpus_max_docs"),
        )
    elif dcfg["loader"] == "nq_rear":
        samples = load_nq_rear(
            dcfg["path"],
            dcfg["corpus_path"],
            n_samples=dcfg.get("n_samples"),
            skip_empty=bool(dcfg.get("skip_empty", True)),
            corpus_max_docs=dcfg.get("corpus_max_docs"),
        )
    else:
        raise ValueError(dcfg["loader"])
    scope = args.scope or ("shared" if dcfg["loader"] in {"nq_open", "nq_rear"} else "sample")
    if scope in {"subset", "shared"} and dcfg["loader"] not in {"graphrag_bench", "multihoprag", "nq_open", "nq_rear"}:
        raise ValueError("--scope subset/shared is supported only with shared-corpus document-QA loaders")
    if args.max_corpus_docs is not None:
        if scope not in {"subset", "shared"}:
            raise ValueError("--max-corpus-docs requires --scope subset or --scope shared")
        if args.max_corpus_docs <= 0:
            raise ValueError("--max-corpus-docs must be positive")
        if samples:
            limited_docs = list(samples[0].context_docs[: args.max_corpus_docs])
            samples = [
                replace(
                    sample,
                    context_docs=limited_docs,
                    metadata={**sample.metadata, "smoke_corpus_doc_limit": args.max_corpus_docs},
                )
                for sample in samples
            ]
    out=Path(args.output_dir or exp.get("output_dir") or ROOT/"results"); seed=int(exp.get("seed",42)); name=Path(llm["config"]["model"]).name.lower()
    run_id=f"zep_docqa__{exp['dataset_name']}__{name}__n{len(samples)}__seed{seed}__top{cfg.get('top_k',5)}__{dt.datetime.now():%Y%m%d-%H%M}"
    # The isolated Neo4j container provides the default ``neo4j`` database.
    # Per-run isolation is provided by Graphiti's group_id, not by inventing a
    # database name (Neo4j does not create that database automatically).
    if cfg.get("neo4j_enabled") and not cfg.get("neo4j_database"): cfg["neo4j_database"]="neo4j"
    from ragbench.methods.memory.zep_document_qa import (
        async_run_document_qa,
        async_run_document_qa_global,
    )
    print(f"Loaded {len(samples)} {exp['dataset_name']} samples; running {run_id}")
    if scope in {"subset", "shared"}:
        if not samples:
            raise ValueError("Cannot run a subset-scoped benchmark with zero samples")
        # Keep the benchmark qid unchanged, but make duplicate question rows
        # distinguishable in traces and predictions (Novel contains one pair).
        qid_counts: dict[str, int] = {}
        for sample in samples:
            qid_counts[sample.qid] = qid_counts.get(sample.qid, 0) + 1
        for row_index, sample in enumerate(samples):
            if qid_counts[sample.qid] > 1:
                sample.sample_id = f"{sample.qid}__row{row_index:04d}"
        corpus_sample = Sample(
            qid=f"{exp['dataset_name']}::corpus",
            question="",
            answers=[],
            context_docs=list(samples[0].context_docs),
            metadata={
                "dataset": exp["dataset_name"],
                "subset": dcfg.get("subset"),
                "corpus_scope": "shared" if dcfg["loader"] in {"multihoprag", "nq_open", "nq_rear"} else "subset",
                "smoke_corpus_doc_limit": args.max_corpus_docs,
            },
            sample_id=f"{exp['dataset_name']}::corpus",
        )
        metrics=asyncio.run(
            async_run_document_qa_global(
                samples,
                corpus_sample,
                cfg,
                out,
                run_id,
                corpus_scope="shared" if dcfg["loader"] in {"multihoprag", "nq_open", "nq_rear"} else "subset",
            )
        )
    else:
        metrics=asyncio.run(async_run_document_qa(samples,cfg,out,run_id))
    (out/"logs").mkdir(parents=True,exist_ok=True); (out/"logs"/f"{run_id}.config.json").write_text(json.dumps({"experiment":exp,"method_config":cfg,"dataset_config":dcfg,"llm_config":llm["config"]},indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
