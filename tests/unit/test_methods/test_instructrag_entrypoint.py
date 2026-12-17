import json
from pathlib import Path

import yaml

from ragbench.core.types import Answer, Sample, Trace
from ragbench.methods.instructrag import instructrag_controlled
from ragbench.methods.instructrag import run_instructrag as run_instructrag_instances


def test_factory_maps_variants_and_does_not_require_other_variants(monkeypatch):
    class Base:
        def __init__(self, **kwargs):
            self.provenance = {}
            self.kwargs = kwargs

    class Controlled(Base):
        def __init__(self, mode, **kwargs):
            super().__init__(**kwargs)
            self.mode = mode

    monkeypatch.setattr(instructrag_controlled, 'InstructRAGICL', Base)
    monkeypatch.setattr(instructrag_controlled, 'ControlledInstructRAG', Controlled)
    for name, expected in [('baseline', None), ('i05', 'planned'), ('i06', 'feedback'), ('i07', 'adaptive')]:
        method = instructrag_controlled.create_instructrag_method(name, repo='dummy')
        assert getattr(method, 'mode', None) == expected
        assert method.provenance['experiment_variant'] == name


def test_one_instance_uses_shared_runner_and_writes_qa_outputs(tmp_path, monkeypatch):
    class FakeMethod:
        def prepare_sample(self, sample):
            pass

        def answer(self, query):
            return Answer('Paris'), Trace(raw_completion='Paris')

    created = []
    def create(name, **kwargs):
        created.append((name, kwargs))
        return FakeMethod()

    sample = Sample('q1', 'Where?', ['Paris'], metadata={'corpus_hash': 'test-hash'})
    monkeypatch.setattr(run_instructrag_instances, 'load', lambda *args, **kwargs: [sample])
    monkeypatch.setattr(instructrag_controlled, 'create_instructrag_method', create)
    demos = tmp_path / 'demos.json'
    demos.write_text('[]')
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({'model': 'fake', 'instructrag_repo': 'fake',
                                      'demos': str(demos), 'datasets': {}}))
    output = tmp_path / 'output'
    run_instructrag_instances.main(['--config', str(config), '--instances', 'i07',
                                    '--datasets', 'hotpotqa', '--output-dir', str(output),
                                    '--tokenizer-model', '/local/tokenizer'])
    assert created[0][0] == 'i07'
    assert created[0][1]['model'] == 'fake'
    assert created[0][1]['tokenizer_model'] == '/local/tokenizer'
    row = json.loads((output / 'predictions/instructrag_i07__hotpotqa.jsonl').read_text())
    assert row['qid'] == 'q1' and row['prediction'] == 'Paris' and row['f1'] == 1.0
    summary = json.loads((output / 'suite_summary.json').read_text())
    assert len(summary) == 1 and summary[0]['n_errors'] == 0


def test_long_form_metrics_cover_all_instances_and_benchmarks(tmp_path, monkeypatch):
    class FakeMethod:
        def prepare_sample(self, sample):
            pass

        def answer(self, query):
            return Answer('correct summary'), Trace(raw_completion='correct summary')

    sample = Sample('q1', 'Summarize', ['incorrect reference', 'correct summary'])
    monkeypatch.setattr(run_instructrag_instances, 'load', lambda *args, **kwargs: [sample])
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({'model': 'fake', 'instructrag_repo': 'fake',
                                      'demos': 'fake', 'datasets': {}}))
    output = tmp_path / 'output'
    datasets = ['msrs-story', 'graphrag-bench-medical', 'graphrag-bench-novel']
    run_instructrag_instances.main(['--config', str(config), '--datasets', *datasets,
                                    '--output-dir', str(output)],
                                   method_factory=lambda **kwargs: FakeMethod())
    for dataset in datasets:
        for variant in run_instructrag_instances.VARIANTS:
            run_id = f'instructrag_{variant}__{dataset}'
            metrics = json.loads((output / 'metrics' / f'{run_id}.json').read_text())
            assert metrics['long_form_reference_policy'] == ('best_rouge_l' if dataset == 'msrs-story' else 'first')
            assert metrics['long_form']['rouge_l'] == (1.0 if dataset == 'msrs-story' else 0.0)
    summary = json.loads((output / 'suite_summary.json').read_text())
    assert len(summary) == 12
    assert all('long_form' in item['metrics'] for item in summary)
