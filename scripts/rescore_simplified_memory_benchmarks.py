#!/usr/bin/env python3
"""Re-score registered simplified LoCoMo/MAB-LME answers with QA EM/F1."""
from __future__ import annotations

import os
import argparse, csv, importlib.util, json, re
from pathlib import Path
from statistics import mean

CODE_ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
QA_METRICS = CODE_ROOT / 'src/ragbench/metrics/em_f1.py'
REGISTRIES = {
    'locomo': RESULTS / 'locomo_7b_artifacts.md',
    'mab_lme': RESULTS / 'code-results-snapshot-20261130/mab_lme_7b_artifacts.md',
}
TARGETS = {'reasonrag','search_r1','stepsearch','mem0','mem0_g','memgpt','memochat','zep','memorybank','memoryos','a_mem','magma','memory_r2'}
LINK = re.compile(r'\[([^]]+)\]\(([^)]+)\)')

def scorer():
    spec=importlib.util.spec_from_file_location('arena_qa_em_f1', QA_METRICS)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.best_score

def method_key(label):
    x=label.lower().replace('$^{g}$','_g').replace('$','').replace(' (async-causal)','').replace('-','_').replace(' ','')
    return {'amem':'a_mem'}.get(x,x)

def artifacts(registry):
    found={}
    for line in registry.read_text(encoding='utf-8').splitlines():
        if not line.startswith('|'): continue
        cells=[x.strip() for x in line.strip('|').split('|')]
        if len(cells)<3 or cells[0].lower()=='method': continue
        key=method_key(cells[0])
        if key not in TARGETS: continue
        links={a.lower():b for a,b in LINK.findall(line)}
        pred=links.get('prediction'); report=links.get('report') or links.get('evaluation')
        if pred and report: found[key]=(pred,report,cells[1])
    # Memory-R2 is listed in the successful-artifact appendix, separate from the table.
    if 'memory_r2' not in found:
        for line in registry.read_text(encoding='utf-8').splitlines():
            if not line.startswith('|') or 'memory_r2__' not in line: continue
            links={a.lower():b for a,b in LINK.findall(line)}
            pred=links.get('prediction'); report=links.get('report') or links.get('evaluation')
            if pred and report: found['memory_r2']=(pred,report,'successful artifact appendix'); break
    return found

def resolve(href):
    p=Path(href); return p if p.is_absolute() else RESULTS/p

def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def run_one(bench, registry, best_score):
    rows=[]; missing=[]; registered=artifacts(registry)
    for key in sorted(TARGETS):
        if key not in registered:
            missing.append({'benchmark':bench,'method':key,'reason':'not registered'}); continue
        pred_href,report_href,old=registered[key]; pp,rp=resolve(pred_href),resolve(report_href)
        if not pp.is_file() or not rp.is_file():
            missing.append({'benchmark':bench,'method':key,'reason':'artifact missing','prediction':str(pp),'report':str(rp)}); continue
        raw=jsonl(pp); report=json.loads(rp.read_text(encoding='utf-8')); records=report.get('records')
        if not isinstance(records,list): raise ValueError(f'missing records[]: {rp}')
        rawmap={(str(x.get('sample_id')),str(x.get('qid'))):x for x in raw}
        if len(rawmap)!=len(raw): raise ValueError(f'duplicate IDs: {pp}')
        details=[]
        for rec in records:
            if bench=='locomo' and str(rec.get('category')) not in {'1','2','3','4'}: continue
            simple=rec.get('prediction_simplified')
            if simple is None: raise ValueError(f'no saved simplified answer: {rp} {rec.get("qid")}')
            k=(str(rec.get('sample_id')),str(rec.get('qid'))); src=rawmap.get(k)
            if src is None or str(src.get('prediction') or '')!=str(rec.get('prediction') or ''):
                raise ValueError(f'prediction/report alignment failed: {pp} {k}')
            gold=rec.get('gold_answers') or src.get('gold_answers') or []
            em,f1=best_score(str(simple),[str(g) for g in gold])
            details.append({'sample_id':k[0],'qid':k[1],'category':rec.get('category'),'prediction_simplified':simple,'gold_answers':gold,'em':em,'f1':f1})
        expected=1540 if bench=='locomo' else 300
        if len(details)!=expected: raise ValueError(f'{bench}/{key}: expected {expected}, got {len(details)}')
        rows.append({'benchmark':bench,'method':key,'n':len(details),'em':mean(x['em'] for x in details),'f1':mean(x['f1'] for x in details),'em_percent':100*mean(x['em'] for x in details),'f1_percent':100*mean(x['f1'] for x in details),'registered_em_f1':old,'prediction_artifact':str(pp),'simplified_report':str(rp),'records':details})
    return rows,missing

def main():
    global RESULTS
    ap=argparse.ArgumentParser(); ap.add_argument('--results-root',type=Path,default=RESULTS); ap.add_argument('--dry-run',action='store_true'); args=ap.parse_args()
    RESULTS=args.results_root
    # Keep registries rooted in the selected Results directory.
    REGISTRIES['locomo']=RESULTS/'locomo_7b_artifacts.md'
    REGISTRIES['mab_lme']=RESULTS/'code-results-snapshot-20261130/mab_lme_7b_artifacts.md'
    best=scorer(); allrows=[]; missing=[]
    for bench,registry in REGISTRIES.items():
        rows,miss=run_one(bench,registry,best); allrows+=rows; missing+=miss
    summary={'scorer':str(QA_METRICS),'simplification':'Use saved records[].prediction_simplified; no model calls','results':[{k:v for k,v in r.items() if k!='records'} for r in allrows],'missing_or_unregistered':missing}
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if args.dry_run: return
    metrics=RESULTS/'metrics'; reports=RESULTS/'reports'; metrics.mkdir(exist_ok=True); reports.mkdir(exist_ok=True)
    base='simplified_qa_em_f1_rescore_20261201'
    (metrics/f'{base}.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (reports/f'{base}.json').write_text(json.dumps({'scorer':str(QA_METRICS),'results':allrows},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (reports/f'{base}.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['benchmark','method','n','em_percent','f1_percent','registered_em_f1','prediction_artifact','simplified_report']
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows({k:r.get(k) for k in fields} for r in allrows)
    print(f'Wrote metrics/{base}.json and reports/{base}.json/.csv under {RESULTS}')

if __name__=='__main__': main()
