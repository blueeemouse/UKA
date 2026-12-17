"""Run InstructRAG baseline and controlled instances independently, serially."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "scripts", ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from ragbench.data.benchmark import BENCHMARK_CONFIGS, load_benchmark_samples
from ragbench.pipelines.run_method import run_method
from scripts.runners._machine_config import apply_machine_overrides, load_config_yaml

VARIANTS = ('baseline', 'i05', 'i06', 'i07')
DATASETS = {
    'locomo': 'locomo', 'mab-lme': 'mab_lme', 'hotpotqa': 'hotpotqa',
    'nq-rear': 'nq_rear', '2wikimultihopqa': 'twowikimultihopqa',
    'graphrag-bench-medical': 'graphrag_bench_medical',
    'graphrag-bench-novel': 'graphrag_bench_novel', 'msrs-story': 'msrs_story',
}


def load(dataset, paths, n_samples=None):
    """Use the common benchmark loader with optional dataset path overrides."""
    benchmark = DATASETS[dataset]
    keys = {
        'locomo': {'path': 'locomo'}, 'mab-lme': {'path': 'mab_lme'},
        'hotpotqa': {'path': 'hotpotqa'},
        'nq-rear': {'path': 'nq_questions', 'corpus_path': 'nq_corpus'},
        'graphrag-bench-medical': {'root': 'graphrag_root'},
        'graphrag-bench-novel': {'root': 'graphrag_root'},
        'msrs-story': {'root': 'msrs_root'},
    }
    overrides = {field: paths[key] for field, key in keys.get(dataset, {}).items()
                 if paths.get(key)}
    if dataset == '2wikimultihopqa' and paths.get('twowiki_root'):
        overrides['path'] = str(Path(paths['twowiki_root']) / 'dev.parquet')
    payload = load_config_yaml(ROOT / "configs" / "datasets" / BENCHMARK_CONFIGS[benchmark], ROOT)
    return load_benchmark_samples(benchmark, payload, n_samples, dataset_overrides=overrides,
                                  question_level=True, chunk_msrs=True)


def main(argv=None, *, selected_instance=None, method_factory=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True, help='YAML model, demonstrations and dataset paths')
    p.add_argument('--datasets', nargs='+', choices=list(DATASETS), default=['hotpotqa'])
    p.add_argument('--instances', nargs='+', choices=VARIANTS,
                   default=[selected_instance] if selected_instance else list(VARIANTS))
    p.add_argument('--n', type=int, default=None, help='Maximum questions per dataset')
    p.add_argument('--ports', nargs='+', type=int, default=[7010], help='One local endpoint port (serial runner)')
    p.add_argument('--base-url', help='OpenAI-compatible endpoint; overrides --ports')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model')
    p.add_argument('--tokenizer-model', help='Local tokenizer path when the API model name is not a local path')
    p.add_argument('--repo')
    p.add_argument('--demos')
    a = p.parse_args(argv)
    if (a.n is not None and a.n < 1) or len(a.ports) != 1:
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
    a.tokenizer_model = a.tokenizer_model or config.get('tokenizer_model')
    a.repo = a.repo or config.get('instructrag_repo')
    a.demos = a.demos or config.get('demos')
    if not all((a.model, a.repo, a.demos)):
        p.error('model, instructrag_repo and demos are required in config or CLI')
    from ragbench.methods.instructrag.instructrag_controlled import create_instructrag_method

    a.output_dir.mkdir(parents=True, exist_ok=False)
    samples = {ds: load(ds, config['datasets'], n_samples=a.n) for ds in a.datasets}
    summary = []
    failures = 0
    for ds, rows in samples.items():
        for variant in a.instances:
            factory = method_factory or (lambda **kwargs: create_instructrag_method(variant, **kwargs))
            tokenizer_options = {'tokenizer_model': a.tokenizer_model} if a.tokenizer_model else {}
            method = factory(
                repo=a.repo, demos_path=a.demos,
                base_url=a.base_url or f'http://127.0.0.1:{a.ports[0]}/v1', model=a.model,
                long=ds.startswith('graphrag-bench') or ds == 'msrs-story',
                **tokenizer_options,
            )
            run_id = f'instructrag_{variant}__{ds}'
            policy = ('best_rouge_l' if ds == 'msrs-story' else
                      'first' if ds.startswith('graphrag-bench-') else None)
            metrics = run_method(method, rows, a.output_dir, run_id, long_form_reference_policy=policy)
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
