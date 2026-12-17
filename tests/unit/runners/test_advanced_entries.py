"""Advanced method entries preserve benchmark-specific dispatch and lifecycle."""
import json
from importlib import import_module

import pytest

from ragbench.core.types import Answer, Document, Sample, Trace
from ragbench.data import benchmark as benchmark_data


@pytest.mark.parametrize('name', ['raptor', 'drag'])
@pytest.mark.parametrize('benchmark', ['hotpotqa', 'nq_rear'])
def test_per_question_prepare(name, benchmark, monkeypatch, tmp_path):
    entry = import_module(f'ragbench.methods.{name}.run_{name}')
    docs = [Document('d', 'evidence')]
    samples = [Sample(str(i), 'question', ['answer'], context_docs=docs) for i in range(2)]
    monkeypatch.setattr(benchmark_data, 'load_benchmark_samples', lambda *args, **kwargs: samples)

    class Method:
        def __init__(self):
            self.prepared = []
        def prepare_sample(self, sample):
            self.prepared.append(sample.qid)
        def answer(self, query):
            return Answer('answer'), Trace(retrieved_docs=docs)

    method = Method()
    monkeypatch.setattr(entry, 'build', lambda *args: method)
    assert entry.main(['--config', str(entry.ROOT / f'configs/experiments/{name}_rag.yaml'),
                       '--benchmark', benchmark, '--output-dir', str(tmp_path), '--run-id', name]) == 0
    rows = [json.loads(x) for x in (tmp_path / f'predictions/{name}.jsonl').read_text().splitlines()]
    assert method.prepared == ['0', '1']
    assert all(row['error'] is None and row['prediction'] == 'answer' for row in rows)


@pytest.mark.parametrize('benchmark,expected', [('hotpotqa', 'sample'), ('nq_rear', 'shared'),
                                                 ('msrs_story', 'shared'), ('locomo', 'memory'),
                                                 ('mab_lme', 'memory')])
def test_graphrag_dispatch(benchmark, expected, monkeypatch, tmp_path):
    from ragbench.methods.graphrag import run_graphrag as entry
    samples = [Sample('q', 'question', ['answer'], context_docs=[Document('d', 'evidence')])]
    monkeypatch.setattr(benchmark_data, 'load_benchmark_samples', lambda *args, **kwargs: samples)
    method = object()
    monkeypatch.setattr(entry, 'build', lambda *args: method)
    calls = []
    for module, function, label in [
        ('ragbench.pipelines.run_method', 'run_method', 'sample'),
        ('ragbench.pipelines.run_memory_benchmark', 'run_memory_benchmark', 'memory'),
        ('ragbench.pipelines.run_document_qa_global', 'run_document_qa_global_benchmark', 'shared'),
    ]:
        monkeypatch.setattr(import_module(module), function,
                            lambda *args, label=label, **kwargs: calls.append((label, args, kwargs)))
    assert entry.main(['--config', str(entry.ROOT / 'configs/experiments/graphrag_rag.yaml'),
                       '--benchmark', benchmark, '--output-dir', str(tmp_path), '--run-id', 'graphrag']) == 0
    assert calls[0][0] == expected
    if expected == 'shared':
        assert calls[0][2]['long_form_reference_policy'] == ('best_rouge_l' if benchmark == 'msrs_story' else 'first')
