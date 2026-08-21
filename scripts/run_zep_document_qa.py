"""Run the isolated Zep/Graphiti Document-QA adapter."""
from __future__ import annotations
import argparse, asyncio, datetime as dt, importlib, json, re, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragbench.data.loaders.hotpotqa import load_hotpotqa
from ragbench.data.loaders.triviaqa import load_triviaqa
from ragbench.data.loaders.twowiki import load_twowiki

def load(path):
    with Path(path).open() as f: return yaml.safe_load(f)
def ref(section):
    p = Path(section["ref"]); data = load(p if p.is_absolute() else ROOT / p)
    data["config"] = {**(data.get("config") or {}), **(section.get("overrides") or {})}; return data
def safe(text): return re.sub(r"[^a-zA-Z0-9_.-]", "_", text)[:250]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--n-samples",type=int); ap.add_argument("--output-dir"); ap.add_argument("--llm-base-url"); args=ap.parse_args()
    exp=load(args.config); method=ref(exp["method"]); dataset=ref(exp["dataset"]); llm=ref(exp["llm"])
    cfg=dict(method["config"]); dcfg=dict(dataset["config"])
    if args.n_samples is not None: dcfg["n_samples"]=args.n_samples
    if args.llm_base_url: cfg["memory_llm_base_url"]=args.llm_base_url; llm["config"]["base_url"]=args.llm_base_url
    if dcfg["loader"] == "hotpotqa": samples=load_hotpotqa(dcfg["path"], n_samples=dcfg.get("n_samples"))
    elif dcfg["loader"] == "triviaqa": samples=load_triviaqa(dcfg["path"], n_samples=dcfg.get("n_samples"), max_search_results=int(dcfg.get("max_search_results",10)))
    elif dcfg["loader"] == "twowiki": samples=load_twowiki(dcfg["path"], n_samples=dcfg.get("n_samples"))
    else: raise ValueError(dcfg["loader"])
    out=Path(args.output_dir or exp.get("output_dir") or ROOT/"results"); seed=int(exp.get("seed",42)); name=Path(llm["config"]["model"]).name.lower()
    run_id=f"zep_docqa__{exp['dataset_name']}__{name}__n{len(samples)}__seed{seed}__top{cfg.get('top_k',5)}__{dt.datetime.now():%Y%m%d-%H%M}"
    # The isolated Neo4j container provides the default ``neo4j`` database.
    # Per-run isolation is provided by Graphiti's group_id, not by inventing a
    # database name (Neo4j does not create that database automatically).
    if cfg.get("neo4j_enabled") and not cfg.get("neo4j_database"): cfg["neo4j_database"]="neo4j"
    from ragbench.methods.memory.zep_document_qa import async_run_document_qa
    print(f"Loaded {len(samples)} {exp['dataset_name']} samples; running {run_id}")
    metrics=asyncio.run(async_run_document_qa(samples,cfg,out,run_id))
    (out/"logs").mkdir(parents=True,exist_ok=True); (out/"logs"/f"{run_id}.config.json").write_text(json.dumps({"experiment":exp,"method_config":cfg,"dataset_config":dcfg,"llm_config":llm["config"]},indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
