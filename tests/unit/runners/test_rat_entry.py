"""RAT dispatch preserves its per-sample and shared-corpus lifecycles."""
import json
from types import SimpleNamespace

import pytest

from ragbench.core.types import Answer, Document, Sample, Trace
from ragbench.data import benchmark as benchmark_data
from ragbench.methods.rat import run_rat


@pytest.mark.parametrize('benchmark,expected_prepares', [('hotpotqa', 2), ('nq_rear', 1)])
def test_rat_docqa_entry(benchmark, expected_prepares, monkeypatch, tmp_path):
    docs = [Document('d', 'evidence')]
    samples = [Sample(str(i), 'question', ['answer'], context_docs=docs) for i in range(2)]
    monkeypatch.setattr(benchmark_data, 'load_benchmark_samples', lambda *a, **kw: samples)

    class Method:
        def __init__(self):
            self.prepared = []
        def prepare_sample(self, sample):
            self.prepared.append(sample.qid)
        def answer(self, query):
            return Answer('answer'), Trace(retrieved_docs=docs)

    method = Method()
    monkeypatch.setattr(run_rat, 'build', lambda *args: method)
    assert run_rat.main(['--config', str(run_rat.ROOT / 'configs/experiments/rat_rag.yaml'),
                         '--benchmark', benchmark, '--output-dir', str(tmp_path), '--run-id', 'rat']) == 0
    rows = [json.loads(line) for line in (tmp_path / 'predictions/rat.jsonl').read_text().splitlines()]
    assert len(method.prepared) == expected_prepares
    assert [row['prediction'] for row in rows] == ['answer', 'answer']
    assert all(row['error'] is None for row in rows)


@pytest.mark.parametrize('benchmark', ['locomo', 'mab_lme'])
def test_rat_conversation_entry_uses_memory_pipeline(benchmark, monkeypatch, tmp_path):
    from importlib import import_module
    pipeline = import_module('ragbench.pipelines.run_memory_benchmark')
    sample = Sample('q', 'question', ['answer'])
    monkeypatch.setattr(benchmark_data, 'load_benchmark_samples', lambda *a, **kw: [sample])
    method = SimpleNamespace()
    monkeypatch.setattr(run_rat, 'build', lambda *args: method)
    calls = []
    monkeypatch.setattr(pipeline, 'run_memory_benchmark', lambda *a, **kw: calls.append((a, kw)))
    assert run_rat.main(['--config', str(run_rat.ROOT / 'configs/experiments/rat_rag.yaml'),
                         '--benchmark', benchmark, '--output-dir', str(tmp_path), '--run-id', 'rat']) == 0
    assert calls[0][0] == (method, [sample])
