#!/usr/bin/env python3
"""Run supported experiments through their existing benchmark runners."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml
from utils.runners._machine_config import apply_machine_overrides

# Only combinations whose existing runner and experiment config have been
# checked belong here. Adding a name does not imply that other pairs work.
RUNS = {
    ("mem0", "locomo"): ("run_mem0_locomo.py", "mem0_locomo.yaml"),
    ("mem0", "mab_lme"): ("run_mem0_mab_lme.py", "mem0_mab_lme.yaml"),
    ("memorybank", "locomo"): ("run_memorybank_locomo.py", "memorybank_locomo.yaml"),
    ("memorybank", "mab_lme"): ("run_memorybank_mab_lme.py", "memorybank_mab_lme.yaml"),
    ("memorybank", "hotpotqa"): ("run_document_qa_memory.py", "memorybank_docqa_hotpotqa.yaml"),
    ("ssr", "locomo"): ("run_ssr_locomo.py", "memorybank_score_pruning_locomo.yaml"),
    ("ssr", "mab_lme"): ("run_ssr_mab_lme.py", "memorybank_score_pruning_mab_lme.yaml"),
    ("ssr", "hotpotqa"): ("run_document_qa_memory.py", "memorybank_score_pruning_docqa_hotpotqa.yaml"),
}

# Main-table classic RAG: conversation benchmarks retain their method-specific
# runners; document-QA benchmarks share the scope-aware config-driven adapter.
for method in ("naive_rag", "rerank_rag", "subquery_rag", "adaptive_rag"):
    RUNS[(method, "locomo")] = (f"run_{method}_locomo.py", f"{method}_locomo.yaml")
    RUNS[(method, "mab_lme")] = (f"run_{method}_mab_lme.py", f"{method}_mab_lme.yaml")
    for benchmark in ("hotpotqa", "nq_rear", "twowikimultihopqa",
                      "graphrag_bench_medical", "graphrag_bench_novel", "msrs_story"):
        RUNS[(method, benchmark)] = ("classic_rag_docqa", f"{method}_docqa.yaml")

# These methods have main-table records for all eight benchmarks. Their
# lifecycle is distinct from dense retrieval: DRAG and RAT are iterative,
# RAPTOR builds a sample tree, and Microsoft GraphRAG builds a local index.
for method in ("drag", "graphrag", "raptor", "rat"):
    for benchmark in ("locomo", "mab_lme", "hotpotqa", "nq_rear",
                      "twowikimultihopqa", "graphrag_bench_medical",
                      "graphrag_bench_novel", "msrs_story"):
        RUNS[(method, benchmark)] = (
            f"methods/{method}/run_{method}.py", f"{method}_rag.yaml"
        )

# Formal MemGPT/Letta results used the paper-aligned agent loop and the eight
# per-benchmark Qwen3.5-27B experiment files below. Scope and sample defaults
# live in the dataset/experiment YAMLs (see docs/unified_runner.md).
MEMGPT_AGENTLOOP = {
    "locomo": "memgpt_agentloop_locomo_qwen35_27b.yaml",
    "mab_lme": "memgpt_agentloop_mab_lme_qwen35_27b.yaml",
    "hotpotqa": "memgpt_agentloop_hotpotqa_qwen35_27b.yaml",
    "nq_rear": "memgpt_agentloop_nq_rear_qwen35_27b.yaml",
    "twowikimultihopqa": "memgpt_agentloop_2wiki_qwen35_27b.yaml",
    "graphrag_bench_medical": "memgpt_agentloop_graphrag_bench_medical_qwen35_27b.yaml",
    "graphrag_bench_novel": "memgpt_agentloop_graphrag_bench_novel_qwen35_27b.yaml",
    "msrs_story": "memgpt_agentloop_msrs_story_qwen35_27b.yaml",
}
for benchmark, filename in MEMGPT_AGENTLOOP.items():
    runner = ("run_memgpt_locomo.py" if benchmark == "locomo" else
              "run_memgpt_mab_lme.py" if benchmark == "mab_lme" else
              "run_document_qa_memory.py")
    RUNS[("memgpt", benchmark)] = (runner, filename)

# TCR is the A-MEM temporal variant. Keep it distinct from the separate
# no-link temporal experiment, which is outside this paper-entry scope.
for benchmark in ("locomo", "mab_lme"):
    suffix = "locomo" if benchmark == "locomo" else "mab_lme"
    RUNS[("tcr", benchmark)] = (
        "run_amem_locomo.py" if benchmark == "locomo" else "run_amem_mab_lme.py",
        f"amem_temporal_snapshot_load_{suffix}.yaml",
    )
for benchmark in ("locomo", "mab_lme"):
    RUNS[("tcr_amem_prompt", benchmark)] = (
        "run_amem_locomo.py" if benchmark == "locomo" else "run_amem_mab_lme.py",
        f"amem_temporal_amem_prompt_snapshot_load_{benchmark}.yaml",
    )
for benchmark, suffix in (("locomo", "locomo"), ("mab_lme", "mab_lme")):
    RUNS[("tcr_no_link", benchmark)] = (
        "run_amem_locomo.py" if benchmark == "locomo" else "run_amem_mab_lme.py",
        f"amem_no_link_temporal_snapshot_load_{suffix}.yaml",
    )
    RUNS[("tcr_no_link_per_query", benchmark)] = (
        "run_amem_locomo.py" if benchmark == "locomo" else "run_amem_mab_lme.py",
        f"amem_no_link_temporal_per_query_snapshot_load_{suffix}.yaml",
    )

# Conversation benchmark runners retain their method-specific lifecycle.
for benchmark, runner in (("locomo", "run_magma_locomo.py"),
                          ("mab_lme", "run_magma_mab_lme.py")):
    RUNS[("magma", benchmark)] = (runner, f"magma_{benchmark}_async_causal.yaml")
for benchmark in ("locomo", "mab_lme"):
    RUNS[("memory_r2", benchmark)] = (
        f"run_memory_r2_{benchmark}.py", f"memory_r2_{benchmark}.yaml"
    )
for method in ("magma", "memory_r2"):
    for benchmark in ("hotpotqa", "nq_rear", "twowikimultihopqa",
                      "graphrag_bench_medical", "graphrag_bench_novel", "msrs_story"):
        suffix = "_async_causal" if method == "magma" else ""
        RUNS[(method, benchmark)] = (
            "run_document_qa_memory.py", f"{method}_docqa_{benchmark}{suffix}.yaml"
        )

for method, runner_prefix in (
    ("amem", "amem"), ("memochat", "memochat"),
    ("memoryos", "memoryos"), ("mem0_g", "mem0_g"),
    ("zep", "zep"),
):
    RUNS[(method, "locomo")] = (
        f"run_{runner_prefix}_locomo.py",
        {
            "mem0_g": "mem0_g_neo4j_locomo.yaml",
            "zep": "zep_locomo_7b_edgefix.yaml",
        }.get(method, f"{runner_prefix}_locomo.yaml"),
    )
    RUNS[(method, "mab_lme")] = (
        f"run_{runner_prefix}_mab_lme.py",
        "zep_mab_lme_7b_edgefix.yaml" if method == "zep" else f"{runner_prefix}_mab_lme.yaml",
    )

# The document-QA runner dispatches by the method class and dataset loader in
# each existing experiment config. Retain each benchmark-specific config.
for method, prefix in (("amem", "amem_docqa"),
                       ("memochat", "memochat_docqa"),
                       ("memoryos", "memoryos_docqa"),
                       ("mem0", "mem0_docqa"),
                       ("memorybank", "memorybank_docqa"),
                       ("ssr", "memorybank_score_pruning_docqa")):
    for benchmark in ("hotpotqa", "nq_rear", "twowikimultihopqa", "graphrag_bench_medical",
                      "graphrag_bench_novel", "msrs_story"):
        RUNS[(method, benchmark)] = (
            "run_document_qa_memory.py", f"{prefix}_{benchmark}.yaml"
        )


# Zep has a dedicated asynchronous runner. Mem0-G's 2Wiki and MSRS
# configurations have distinct historical filenames and Neo4j settings.
for benchmark in ("hotpotqa", "nq_rear", "twowikimultihopqa",
                  "graphrag_bench_medical", "graphrag_bench_novel", "msrs_story"):
    RUNS[("zep", benchmark)] = ("run_zep_doc_qa.py", f"zep_docqa_{benchmark}.yaml")
    config = {
        "hotpotqa": "mem0_g_docqa_neo4j_hotpotqa.yaml",
        "twowikimultihopqa": "mem0_g_docqa_neo4j_twowikimultihopqa.yaml",
        "msrs_story": "mem0_g_docqa_msrs_story_longform.yaml",
    }.get(benchmark, f"mem0_g_docqa_{benchmark}.yaml")
    RUNS[("mem0_g", benchmark)] = ("run_document_qa_memory.py", config)


# Reuse the existing variant-aware runners and experiment settings for RSR.
# Some load-mode configurations require saved snapshots.
for benchmark, suffix in (("locomo", "locomo"), ("mab_lme", "longmemeval")):
    RUNS[("rsr", benchmark)] = (
        f"run_mem0_{suffix}.py",
        {"locomo": "mem0_rerank_locomo_qwen25_7b_snapshot_build_8008.yaml",
         "mab_lme": "mem0_rerank_mab_lme_qwen25_7b_snapshot_build_8010.yaml"}[benchmark],
    )
for benchmark in ("hotpotqa", "nq_rear", "twowikimultihopqa",
                  "graphrag_bench_medical", "graphrag_bench_novel", "msrs_story"):
    rsr_config = {
        "hotpotqa": "mem0_docqa_rerank_hotpotqa_qwen25_7b_snapshot_build_8010.yaml",
        "twowikimultihopqa": "mem0_docqa_rerank_twowikimultihopqa_qwen25_7b_snapshot_build_8010.yaml",
    }.get(benchmark, f"mem0_docqa_rerank_{benchmark}_qwen25_7b_snapshot_load.yaml")
    RUNS[("rsr", benchmark)] = ("run_document_qa_memory.py", rsr_config)

# RSR's truncate control answers from the direct top-k prefix of the same Mem0
# state. Keep it separately addressable from reranking.
RUNS[("rsr_truncate", "locomo")] = (
    "run_mem0_locomo.py", "mem0_rerank_truncate_locomo_qwen25_7b_snapshot_load_8008.yaml"
)
RUNS[("rsr_truncate", "mab_lme")] = (
    "run_mem0_mab_lme.py", "mem0_rerank_truncate_mab_lme_qwen25_7b_snapshot_load_8010.yaml"
)
for benchmark, filename in {
    "hotpotqa": "mem0_docqa_truncate_hotpotqa_qwen25_7b_snapshot_load_8010.yaml",
    "nq_rear": "mem0_docqa_truncate_nq_rear_qwen25_7b_snapshot_load_8008.yaml",
    "twowikimultihopqa": "mem0_docqa_truncate_twowikimultihopqa_qwen25_7b_snapshot_load_8010.yaml",
    "graphrag_bench_medical": "mem0_docqa_truncate_graphrag_bench_medical_qwen25_7b_snapshot_load_8008.yaml",
    "graphrag_bench_novel": "mem0_docqa_truncate_graphrag_bench_novel_qwen25_7b_snapshot_load_8008.yaml",
    "msrs_story": "mem0_docqa_truncate_msrs_story_qwen25_7b_snapshot_load_8008.yaml",
}.items():
    RUNS[("rsr_truncate", benchmark)] = ("run_document_qa_memory.py", filename)


INSTRUCTRAG_BENCHMARKS = {
    "locomo": "locomo", "mab_lme": "mab-lme",
    "hotpotqa": "hotpotqa", "nq_rear": "nq-rear",
    "twowikimultihopqa": "2wikimultihopqa",
    "graphrag_bench_medical": "graphrag-bench-medical",
    "graphrag_bench_novel": "graphrag-bench-novel",
    "msrs_story": "msrs-story",
}
INSTRUCTRAG_VARIANTS = {
    "instructrag": "baseline", "ir_pr": "i05", "ir_fr": "i06", "efs": "i07",
}
for method in INSTRUCTRAG_VARIANTS:
    for benchmark in INSTRUCTRAG_BENCHMARKS:
        RUNS[(method, benchmark)] = ("run_instructrag.py", "instructrag_suite.example.yaml")

# These three RAG methods have per-benchmark main-table experiment records in
# docs/main_table_methods_provenance.json, including resolved configs. Each
# method dispatches directly to its dedicated conversation or DocQA entry point.
for benchmark, config in {
    "locomo": "reasonrag_locomo.yaml",
    "mab_lme": "reasonrag_mab_lme.yaml",
    "hotpotqa": "reasonrag_docqa_hotpotqa.yaml",
    "nq_rear": "reasonrag_docqa_nq_rear.yaml",
    "twowikimultihopqa": "reasonrag_docqa_2wikimultihopqa.yaml",
    "graphrag_bench_medical": "reasonrag_docqa_graphrag_bench_medical.yaml",
    "graphrag_bench_novel": "reasonrag_docqa_graphrag_bench_novel.yaml",
    "msrs_story": "reasonrag_docqa_msrs_story.yaml",
}.items():
    runner = "run_reasonrag_memory.py" if benchmark in {"locomo", "mab_lme"} else "run_reasonrag_doc_qa.py"
    RUNS[("reasonrag", benchmark)] = (runner, config)

for benchmark, config in {
    "locomo": "search_r1_locomo.yaml",
    "mab_lme": "search_r1_mab_lme.yaml",
    "hotpotqa": "search_r1_docqa_hotpotqa.yaml",
    "nq_rear": "search_r1_docqa_nq_rear.yaml",
    "twowikimultihopqa": "search_r1_docqa_2wikimultihopqa.yaml",
    "graphrag_bench_medical": "search_r1_docqa_graphrag_bench_medical_obs500.yaml",
    "graphrag_bench_novel": "search_r1_docqa_graphrag_bench_novel_obs500.yaml",
    # The main-table run used gen2048 with the standard 500-token observation
    # budget. The obs2048 YAML is a diagnostic variant, not the table run.
    "msrs_story": "search_r1_docqa_msrs_story.yaml",
}.items():
    runner = "run_search_r1_memory.py" if benchmark in {"locomo", "mab_lme"} else "run_search_r1_doc_qa.py"
    RUNS[("search_r1", benchmark)] = (runner, config)

for benchmark, config in {
    "locomo": "stepsearch_locomo.yaml",
    "mab_lme": "stepsearch_mab_lme.yaml",
    "hotpotqa": "stepsearch_docqa_hotpotqa.yaml",
    "nq_rear": "stepsearch_docqa_nq_rear.yaml",
    "twowikimultihopqa": "stepsearch_docqa_2wikimultihopqa.yaml",
    "graphrag_bench_medical": "stepsearch_docqa_graphrag_bench_medical.yaml",
    "graphrag_bench_novel": "stepsearch_docqa_graphrag_bench_novel.yaml",
    "msrs_story": "stepsearch_docqa_msrs_story.yaml",
}.items():
    runner = "run_stepsearch_memory.py" if benchmark in {"locomo", "mab_lme"} else "run_stepsearch_doc_qa.py"
    RUNS[("stepsearch", benchmark)] = (runner, config)

_METHOD_RUNNER_FAMILIES = {
    "instructrag": ("run_instructrag.py",),
    "naive_rag": ("run_naive_rag_locomo.py", "run_naive_rag_mab_lme.py"),
    "rerank_rag": ("run_rerank_rag_locomo.py", "run_rerank_rag_mab_lme.py"),
    "subquery_rag": ("run_subquery_rag_locomo.py", "run_subquery_rag_mab_lme.py"),
    "adaptive_rag": ("run_adaptive_rag_locomo.py", "run_adaptive_rag_mab_lme.py"),
    "reasonrag": ("run_reasonrag_memory.py", "run_reasonrag_doc_qa.py"),
    "search_r1": ("run_search_r1_memory.py", "run_search_r1_doc_qa.py"),
    "stepsearch": ("run_stepsearch_memory.py", "run_stepsearch_doc_qa.py"),
    "amem": ("run_amem_locomo.py", "run_amem_mab_lme.py"),
    "magma": ("run_magma_locomo.py", "run_magma_mab_lme.py"),
    "memory_r2": ("run_memory_r2_locomo.py", "run_memory_r2_mab_lme.py"),
    "mem0": ("run_mem0_locomo.py", "run_mem0_mab_lme.py"),
    "mem0_g": ("run_mem0_g_locomo.py", "run_mem0_g_mab_lme.py"),
    "memorybank": ("run_memorybank_locomo.py", "run_memorybank_mab_lme.py"),
    "ssr": ("run_ssr_locomo.py", "run_ssr_mab_lme.py"),
    "memochat": ("run_memochat_locomo.py", "run_memochat_mab_lme.py"),
    "memoryos": ("run_memoryos_locomo.py", "run_memoryos_mab_lme.py"),
    "memgpt": ("run_memgpt_locomo.py", "run_memgpt_mab_lme.py"),
    "zep": ("run_zep_locomo.py", "run_zep_mab_lme.py", "run_zep_doc_qa.py"),
}
_RUNNER_PATHS = {runner: f"methods/{family}/{runner}"
                 for family, runners in _METHOD_RUNNER_FAMILIES.items() for runner in runners}
for _pair, (_runner, _config) in list(RUNS.items()):
    if _runner in _RUNNER_PATHS:
        RUNS[_pair] = (_RUNNER_PATHS[_runner], _config)
    if _pair[0] in {"rsr", "rsr_truncate"} and _pair[1] in {"locomo", "mab_lme"}:
        _suffix = "locomo" if _pair[1] == "locomo" else "mab_lme"
        RUNS[_pair] = (f"methods/{_pair[0]}/run_{_pair[0]}_{_suffix}.py", _config)
    if _pair[0] in {"tcr", "tcr_amem_prompt", "tcr_no_link", "tcr_no_link_per_query"}:
        _suffix = "locomo" if _pair[1] == "locomo" else "mab_lme"
        RUNS[_pair] = (f"methods/{_pair[0]}/run_{_pair[0]}_{_suffix}.py", _config)
    if _pair[0] in {"ir_pr", "ir_fr", "efs"}:
        RUNS[_pair] = (f"methods/{_pair[0]}/run_{_pair[0]}.py", _config)

_DOCQA_FAMILIES = {
    "amem": "amem", "mem0": "mem0", "mem0_g": "mem0_g",
    "rsr": "rsr", "rsr_truncate": "rsr_truncate", "memorybank": "memorybank",
    "ssr": "ssr", "memgpt": "memgpt", "memochat": "memochat",
    "memoryos": "memoryos", "magma": "magma", "memory_r2": "memory_r2",
}
for _pair, (_runner, _config) in list(RUNS.items()):
    if _runner == "run_document_qa_memory.py":
        RUNS[_pair] = (f"methods/{_DOCQA_FAMILIES[_pair[0]]}/run_{_DOCQA_FAMILIES[_pair[0]]}_doc_qa.py", _config)
    elif _runner == "classic_rag_docqa":
        RUNS[_pair] = (f"methods/{_pair[0]}/run_{_pair[0]}_doc_qa.py", _config)



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--method", help="Method name (use --list to see supported combinations)")
    parser.add_argument("--benchmark", help="Benchmark name (use --list to see supported combinations)")
    parser.add_argument("--config", type=Path, help="Override the default experiment configuration")
    parser.add_argument("--user-config", type=Path, help="User paths and service endpoints YAML")
    parser.add_argument(
        "--fresh-memory", action="store_true",
        help="Build TCR/RSR memory state during this run instead of loading a saved snapshot",
    )
    parser.add_argument("--list", action="store_true", help="List supported combinations")
    parser.add_argument("--dry-run", action="store_true", help="Print the selected command without running it")
    parser.add_argument(
        "--show-config", action="store_true",
        help="Print the selected experiment and referenced configs after machine overrides, then exit",
    )
    args, extra = parser.parse_known_args(argv)
    if args.list:
        for method, benchmark in sorted(RUNS):
            print(f"{method}\t{benchmark}")
        return 0
    if not args.method or not args.benchmark:
        parser.error("--method and --benchmark are required (or use --list)")
    pair = (args.method.lower(), args.benchmark.lower())
    if pair not in RUNS:
        parser.error(f"unsupported method/benchmark combination: {pair[0]}/{pair[1]}; use --list")
    runner, default_config = RUNS[pair]
    fresh_methods = {"tcr", "tcr_amem_prompt", "tcr_no_link",
                     "tcr_no_link_per_query", "rsr", "rsr_truncate"}
    if args.fresh_memory and pair[0] not in fresh_methods:
        parser.error("--fresh-memory is supported for TCR and RSR variants")
    if args.fresh_memory:
        os.environ["RAGBENCH_FRESH_MEMORY"] = "1"
        os.environ["RAGBENCH_FRESH_MEMORY_METHOD"] = pair[0]
        os.environ["RAGBENCH_FRESH_MEMORY_BENCHMARK"] = pair[1]
    else:
        for key in ("RAGBENCH_FRESH_MEMORY", "RAGBENCH_FRESH_MEMORY_METHOD",
                    "RAGBENCH_FRESH_MEMORY_BENCHMARK"):
            os.environ.pop(key, None)
    source_config = args.config.expanduser().resolve() if args.config else ROOT / "configs" / "experiments" / default_config
    if not source_config.is_file():
        parser.error(f"experiment configuration not found: {source_config}")
    machine_config_path = (
        args.user_config.expanduser().resolve() if args.user_config else
        ROOT / "configs" / "user.yaml"
    )
    if not args.user_config and not machine_config_path.is_file():
        machine_config_path = None
    config = source_config
    user = {}
    if machine_config_path:
        try:
            user = yaml.safe_load(machine_config_path.read_text(encoding="utf-8")) or {}
            if not isinstance(user, dict):
                parser.error("--user-config must contain a YAML mapping")
            os.environ["RAGBENCH_USER_CONFIG"] = str(machine_config_path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            parser.error(f"could not prepare machine configuration: {exc}")
    else:
        os.environ.pop("RAGBENCH_USER_CONFIG", None)
    script = ROOT / runner if runner.startswith("methods/") else ROOT / "utils" / "runners" / runner
    command = [sys.executable, str(script), "--config", str(config)]
    classic_docqa = runner.endswith("_doc_qa.py") and pair[0] in {
        "naive_rag", "rerank_rag", "subquery_rag", "adaptive_rag"
    }
    needs_dataset_config = classic_docqa or pair[0] in {"drag", "graphrag", "raptor", "rat"}
    if needs_dataset_config:
        command += ["--method", pair[0], "--benchmark", pair[1]]
    if needs_dataset_config:
        dataset_name = {
            "twowikimultihopqa": "twowikimultihopqa",
            "graphrag_bench_medical": "graphrag_bench_medical",
            "graphrag_bench_novel": "graphrag_bench_novel",
        }.get(pair[1], pair[1])
        dataset_config = ROOT / "configs" / "datasets" / f"{dataset_name}.yaml"
        command += ["--dataset-config", str(dataset_config)]
    if pair[0] in INSTRUCTRAG_VARIANTS:
        if any(arg == key or arg.startswith(key + "=") for arg in extra
               for key in ("--datasets", "--instances")):
            parser.error("use --method and --benchmark to select one InstructRAG variant and dataset")
        dataset = INSTRUCTRAG_BENCHMARKS[pair[1]]
        command += ["--datasets", dataset, "--instances", INSTRUCTRAG_VARIANTS[pair[0]]]
        command += ["--output-dir", str(user.get("paths", {}).get("output_dir", ROOT / "results"))]
        if user.get("services", {}).get("llm_base_url"):
            command += ["--base-url", str(user["services"]["llm_base_url"])]
        # Preserve the common spelling for small samples; the runner uses --n.
        extra = ["--n" if item == "--n-samples" else
                 "--n=" + item.split("=", 1)[1] if item.startswith("--n-samples=") else item
                 for item in extra]
    command += extra
    if args.show_config:
        config_files: dict[str, dict] = {}
        def display_path(path: Path) -> str:
            resolved = path.resolve()
            try:
                return str(resolved.relative_to(ROOT))
            except ValueError:
                return str(resolved)

        def redact(value):
            if isinstance(value, dict):
                return {
                    key: ("***" if any(token in key.lower() for token in
                                        ("api_key", "password", "secret", "access_token", "auth_token"))
                          else redact(child))
                    for key, child in value.items()
                }
            if isinstance(value, list):
                return [redact(child) for child in value]
            return value

        def collect(path: Path) -> None:
            resolved = path.resolve()
            label = display_path(resolved)
            if label in config_files or not resolved.is_file():
                return
            payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return
            payload = apply_machine_overrides(payload, resolved, ROOT)
            config_files[label] = redact(payload)
            refs = []

            def find_refs(value):
                if isinstance(value, dict):
                    ref = value.get("ref")
                    if isinstance(ref, str):
                        ref_path = Path(ref)
                        if not ref_path.is_absolute():
                            ref_path = ROOT / ref_path
                        refs.append(ref_path)
                    for child in value.values():
                        find_refs(child)
                elif isinstance(value, list):
                    for child in value:
                        find_refs(child)

            find_refs(payload)
            for ref_path in refs:
                collect(ref_path)

        def deep_merge(base: dict, update: dict) -> dict:
            result = dict(base)
            for key, value in update.items():
                if isinstance(value, dict) and isinstance(result.get(key), dict):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value
            return result

        def resolve_refs(value):
            if isinstance(value, list):
                return [resolve_refs(item) for item in value]
            if not isinstance(value, dict):
                return value
            if isinstance(value.get("ref"), str):
                ref_path = Path(value["ref"])
                if not ref_path.is_absolute():
                    ref_path = ROOT / ref_path
                collect(ref_path)
                base = yaml.safe_load(ref_path.read_text(encoding="utf-8")) or {}
                base = apply_machine_overrides(base, ref_path, ROOT)
                overrides = value.get("overrides") or {}
                if isinstance(overrides, dict) and isinstance(base.get("config"), dict):
                    base["config"] = deep_merge(base["config"], overrides)
                extras = {key: child for key, child in value.items()
                          if key not in {"ref", "overrides"}}
                return resolve_refs(deep_merge(base, extras))
            return {key: resolve_refs(child) for key, child in value.items()}

        collect(config)
        experiment_payload = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        experiment_payload = apply_machine_overrides(experiment_payload, config, ROOT)
        resolved_experiment = resolve_refs(experiment_payload)
        resolved_datasets = {}
        for arg_index, arg in enumerate(command[:-1]):
            if arg == "--dataset-config":
                dataset_path = Path(command[arg_index + 1])
                collect(dataset_path)
                dataset_payload = yaml.safe_load(dataset_path.read_text(encoding="utf-8")) or {}
                resolved_datasets[dataset_path.stem] = apply_machine_overrides(
                    dataset_payload, dataset_path, ROOT
                )
        summary = {
            "method": pair[0],
            "benchmark": pair[1],
            "runner": display_path(script),
            "config_sources": config_files,
            "resolved_experiment": redact(resolved_experiment),
            "resolved_datasets": redact(resolved_datasets),
            "runner_command": command,
            "machine_config": redact(user) if user else None,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    print("Running:", shlex.join(command), flush=True)
    if args.fresh_memory:
        print("Fresh memory state: enabled (configuration is applied in memory)", flush=True)
    if args.dry_run:
        return 0
    environment = os.environ.copy()
    if machine_config_path:
        environment["RAGBENCH_USER_CONFIG"] = str(machine_config_path)
    else:
        environment.pop("RAGBENCH_USER_CONFIG", None)
    return subprocess.call(command, cwd=ROOT, env=environment)


if __name__ == "__main__":
    raise SystemExit(main())
