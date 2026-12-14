"""Method-specific conversation entries construct the intended method."""
import importlib
import sys

import pytest

from ragbench.core.types import Sample
from run import ROOT, RUNS


@pytest.mark.parametrize('benchmark', ['locomo', 'mab_lme'])
def test_magma_runner_constructs_magma_and_calls_memory_pipeline(monkeypatch, tmp_path, benchmark):
    runner = importlib.import_module(f'ragbench.methods.magma.run_magma_{benchmark}')
    captured = {}
    class FakeMAGMA:
        def __init__(self, config, answer_llm):
            captured['config'] = config
            captured['llm'] = answer_llm
    monkeypatch.setattr(runner, 'MAGMAMemoryMethod', FakeMAGMA)
    monkeypatch.setattr(runner, 'LocalVLLMClient', lambda **kwargs: 'fake-llm')
    monkeypatch.setattr(runner, '_set_torch_seed', lambda seed: {})
    monkeypatch.setattr(runner, '_write_resolved_config', lambda *a, **kw: None)
    sample = Sample(qid='s', question='', answers=[], qa_items=[])
    if benchmark == 'locomo':
        monkeypatch.setattr(runner, 'load_locomo', lambda *a, **kw: [sample])
    else:
        monkeypatch.setattr(runner, 'load_conversation_samples', lambda *a, **kw: [sample])
    def pipeline(method, samples, *args, **kwargs):
        captured['method'] = method
        captured['samples'] = samples
        return {'n_questions': 0}
    monkeypatch.setattr(runner, 'run_memory_benchmark', pipeline)
    config = ROOT / 'configs/experiments' / RUNS['magma', benchmark][1]
    monkeypatch.setattr(sys, 'argv', ['run_magma.py', '--config', str(config), '--output-dir', str(tmp_path), '--run-id', 'unit'])
    assert runner.main() == 0
    assert isinstance(captured['method'], FakeMAGMA)
    assert captured['config'].method_name == 'magma'
    assert captured['llm'] == 'fake-llm'
    assert captured['samples'] == [sample]


@pytest.mark.parametrize('benchmark', ['locomo', 'mab_lme'])
def test_stepsearch_runner_constructs_stepsearch_and_calls_memory_pipeline(monkeypatch, tmp_path, benchmark):
    runner = importlib.import_module('ragbench.methods.stepsearch.run_stepsearch_memory')
    captured = {}
    class FakeStepSearch:
        def __init__(self, *, retriever, config, answer_llm):
            captured.update(retriever=retriever, config=config, llm=answer_llm)
    monkeypatch.setattr(runner, 'StepSearchRAG', FakeStepSearch)
    monkeypatch.setattr(runner, 'DenseRetriever', lambda **kwargs: 'fake-retriever')
    monkeypatch.setattr(runner, 'LocalVLLMClient', lambda **kwargs: 'fake-llm')
    monkeypatch.setattr(runner, '_set_torch_seed', lambda seed: {})
    sample = Sample(qid='s', question='', answers=[], qa_items=[])
    monkeypatch.setattr(runner, '_symbol', lambda name: lambda **kwargs: [sample])
    def pipeline(method, samples, *args, **kwargs):
        captured['method'] = method
        captured['samples'] = samples
        return {'n_questions': 0}
    monkeypatch.setattr(runner, 'run_memory_benchmark', pipeline)
    config = ROOT / 'configs/experiments' / RUNS['stepsearch', benchmark][1]
    monkeypatch.setattr(sys, 'argv', ['run_stepsearch_memory.py', '--config', str(config), '--output-dir', str(tmp_path), '--run-id', 'unit'])
    assert runner.main() == 0
    assert isinstance(captured['method'], FakeStepSearch)
    assert captured['config'].method_name == 'stepsearch'
    assert captured['retriever'] == 'fake-retriever'
    assert captured['llm'] == 'fake-llm'
    assert captured['samples'] == [sample]


@pytest.mark.parametrize('method_name,class_name', [
    ('tcr', 'AMemTemporalMethod'),
    ('tcr_amem_prompt', 'AMemTemporalAmemPromptMethod'),
    ('tcr_no_link', 'AMemNoLinkTemporalMethod'),
    ('tcr_no_link_per_query', 'AMemNoLinkTemporalPerQueryMethod'),
    ('rsr', 'Mem0RerankMemoryMethod'),
    ('rsr_truncate', 'Mem0MemoryMethod'),
])
@pytest.mark.parametrize('benchmark', ['locomo', 'mab_lme'])
def test_instance_runner_constructs_own_method(monkeypatch, tmp_path, method_name, class_name, benchmark):
    runner = importlib.import_module(f'ragbench.methods.{method_name}.run_{method_name}_{benchmark}')
    captured = {}
    class FakeMethod:
        def __init__(self, config, answer_llm):
            captured.update(config=config, llm=answer_llm)
    monkeypatch.setattr(runner, class_name, FakeMethod)
    monkeypatch.setattr(runner, 'LocalVLLMClient', lambda **kwargs: 'fake-llm')
    monkeypatch.setattr(runner, '_set_torch_seed', lambda seed: {})
    monkeypatch.setattr(runner, '_write_resolved_config', lambda *a, **kw: None)
    sample = Sample(qid='s', question='', answers=[], qa_items=[])
    if benchmark == 'locomo':
        monkeypatch.setattr(runner, 'load_locomo', lambda *a, **kw: [sample])
    else:
        monkeypatch.setattr(runner, 'load_conversation_samples', lambda *a, **kw: [sample])
    def pipeline(method, samples, *args, **kwargs):
        captured['method'] = method
        captured['samples'] = samples
        return {'n_questions': 0}
    monkeypatch.setattr(runner, 'run_memory_benchmark', pipeline)
    config = ROOT / 'configs/experiments' / RUNS[method_name, benchmark][1]
    monkeypatch.setattr(sys, 'argv', ['run_instance.py', '--config', str(config), '--output-dir', str(tmp_path), '--run-id', 'unit'])
    assert runner.main() == 0
    assert isinstance(captured['method'], FakeMethod)
    assert captured['llm'] == 'fake-llm'
    assert captured['samples'] == [sample]
