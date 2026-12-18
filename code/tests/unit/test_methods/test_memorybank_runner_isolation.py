import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

@pytest.mark.parametrize('dataset,wrappers', [
    ('locomo', ['score_pruning_locomo']),
    ('longmemeval', ['score_pruning_longmemeval']),
])
def test_imports_do_not_change_baseline(dataset, wrappers):
    baseline = importlib.import_module('run_memorybank_' + dataset)
    loader = 'load_locomo' if dataset == 'locomo' else 'load_conversation_samples'
    names = ['MemoryBankMemoryMethod', 'MemoryBankConfig', loader]
    original = [getattr(baseline, name) for name in names]
    for name in wrappers:
        sys.modules.pop('run_memorybank_' + name, None)
        importlib.import_module('run_memorybank_' + name)
        assert [getattr(baseline, name) for name in names] == original

@pytest.mark.parametrize('dataset', ['locomo', 'longmemeval'])
def test_runner_uses_explicit_method_and_loader(dataset, monkeypatch, tmp_path):
    runner = importlib.import_module('run_memorybank_' + dataset)
    args = dict(config='test.yaml', data_path=None, n_samples=None, llm_model=None,
                llm_base_url=None, llm_api_key=None, memory_llm_model=None,
                memory_llm_base_url=None, memory_snapshot_mode=None,
                memory_snapshot_dir=None, output_dir=str(tmp_path), run_id='test',
                prepare_only=False)
    monkeypatch.setattr(runner, '_parse_args', lambda: SimpleNamespace(**args))
    monkeypatch.setattr(runner, '_load_yaml', lambda _: {'method':'method','dataset':'dataset','llm':'llm'})
    payloads = {'method': {'config': {'top_k': 3}}, 'dataset': {'loader': 'test:loader', 'config': {'path': 'dataset.json', 'n_samples': 2}}, 'llm': {'config': {}}}
    monkeypatch.setattr(runner, '_load_ref_config', lambda name, root: payloads[name])
    monkeypatch.setattr(runner, '_set_torch_seed', lambda seed: {})
    monkeypatch.setattr(runner, '_write_resolved_config', lambda *a, **kw: None)
    monkeypatch.setattr(runner, '_git_info', lambda *a: {})
    monkeypatch.setattr(runner, 'LocalVLLMClient', lambda **kw: 'llm')
    calls = {}
    class Config:
        def __init__(self, **kw): self.values = kw
    class Method:
        def __init__(self, *, config, answer_llm): self.config, self.answer_llm = config, answer_llm
    def loader(path, *, n_samples):
        calls['load'] = (path, n_samples)
        return ['sample']
    def run(method, samples, **kwargs):
        calls['run'] = (method, samples, kwargs)
        return {}
    monkeypatch.setattr(runner, 'run_memory_benchmark', run)
    assert runner.main(method_class=Method, config_class=Config, data_loader=loader) == 0
    method, samples, kwargs = calls['run']
    assert calls['load'] == ('dataset.json', 2)
    assert isinstance(method, Method) and isinstance(method.config, Config)
    assert method.config.values['top_k'] == 3 and method.answer_llm == 'llm'
    assert samples == ['sample'] and kwargs['run_id'] == 'test'
