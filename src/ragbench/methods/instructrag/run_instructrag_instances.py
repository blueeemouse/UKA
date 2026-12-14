"""Run InstructRAG baseline and controlled instances independently, serially."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "scripts", ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from ragbench.data.instructrag_suite import COUNTS, load
from ragbench.pipelines.run_method import run_method
from scripts._machine_config import apply_machine_overrides

VARIANTS = ('baseline', 'i05', 'i06', 'i07')


def main(argv=None, *, selected_instance=None, method_factory=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True, help='YAML model, demonstrations and dataset paths')
    p.add_argument('--datasets', nargs='+', choices=list(COUNTS), default=['hotpotqa'])
    p.add_argument('--instances', nargs='+', choices=VARIANTS,
                   default=[selected_instance] if selected_instance else list(VARIANTS))
    p.add_argument('--n', type=int, default=3, help='First N questions per dataset')
    p.add_argument('--ports', nargs='+', type=int, default=[7010], help='One local endpoint port (serial runner)')
    p.add_argument('--base-url', help='OpenAI-compatible endpoint; overrides --ports')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model')
    p.add_argument('--repo')
    p.add_argument('--demos')
    a = p.parse_args(argv)
    if a.n < 1 or len(a.ports) != 1:
        p.error('--n must be positive and exactly one --ports value is required')
    if len(set(a.datasets)) != len(a.datasets) or len(set(a.instances)) != len(a.instances):
        p.error('datasets and instances must not contain duplicates')
    if selected_instance is not None and a.instances != [selected_instance]:
        p.error(f'this entry point requires --instances {selected_instance}')
    import yaml
    config = yaml.safe_load(a.config.read_text(encoding='utf-8'))
    config = apply_machine_overrides(config, a.config, ROOT)
    if not isinstance(config, dict) or not isinstance(config.get('datasets'), dict):
        p.error('config must contain a datasets mapping')
    a.model = a.model or config.get('model')
    a.repo = a.repo or config.get('instructrag_repo')
    a.demos = a.demos or config.get('demos')
    if not all((a.model, a.repo, a.demos)):
        p.error('model, instructrag_repo and demos are required in config or CLI')
    from ragbench.methods.instructrag.instructrag_controlled import create_instructrag_method

    a.output_dir.mkdir(parents=True, exist_ok=False)
    samples = {ds: load(ds, config['datasets'], n_samples=a.n) for ds in a.datasets}
    paths = [Path(__file__), ROOT / 'src/ragbench/data/instructrag_suite.py',
             ROOT / 'src/ragbench/methods/instructrag/instructrag.py',
             ROOT / 'src/ragbench/methods/instructrag/instructrag_controlled.py',
             ROOT / 'src/ragbench/pipelines/run_method.py']
    manifest = {'config': vars(a), 'config_sha256': hashlib.sha256(a.config.read_bytes()).hexdigest(),
                'demos_sha256': hashlib.sha256(Path(a.demos).read_bytes()).hexdigest(),
                'code_hashes': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in paths},
                'samples': {ds: [{'qid': sample.qid, 'corpus_hash': sample.metadata['corpus_hash']}
                                 for sample in rows] for ds, rows in samples.items()},
                'execution': 'independent serial runs; no cross-method response cache',
                'metric_protocol': 'raw QA EM/F1; answer simplification not included'}
    (a.output_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + '\n')
    summary = []
    failures = 0
    for ds, rows in samples.items():
        for variant in a.instances:
            factory = method_factory or (lambda **kwargs: create_instructrag_method(variant, **kwargs))
            method = factory(
                repo=a.repo, demos_path=a.demos,
                base_url=a.base_url or f'http://127.0.0.1:{a.ports[0]}/v1', model=a.model,
                long=ds.startswith('graphrag-bench') or ds == 'msrs-story',
            )
            run_id = f'instructrag_{variant}__{ds}'
            metrics = run_method(method, rows, a.output_dir, run_id)
            predictions = [json.loads(line) for line in
                           (a.output_dir / 'predictions' / f'{run_id}.jsonl').read_text().splitlines() if line.strip()]
            errors = sum(bool(row.get('error')) for row in predictions)
            failures += errors
            summary.append({'dataset': ds, 'variant': variant, 'run_id': run_id,
                            'n_errors': errors, 'metrics': metrics})
            print(ds, variant, json.dumps(metrics, ensure_ascii=False), flush=True)
    (a.output_dir / 'suite_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
