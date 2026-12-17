"""GraphRAG receives the configured local embedding service endpoint."""
from pathlib import Path

import yaml

from scripts.runners import _machine_config
from ragbench.data import benchmark as benchmark_data
from ragbench.methods.graphrag import run_graphrag
from importlib import import_module
from ragbench.core.types import Sample


def test_graphrag_cli_passes_embedding_url_to_builder(monkeypatch, tmp_path):
    config = {'llm': {'model': 'fake', 'base_url': 'http://llm/v1'},
              'embedding': {'model_name_or_path': 'model'}, 'graphrag': {}}
    monkeypatch.setattr(_machine_config, 'load_config_yaml', lambda *args: config)
    monkeypatch.setattr(benchmark_data, 'load_benchmark_samples', lambda *args, **kwargs: [Sample('q', 'q', ['a'])])
    monkeypatch.setattr(import_module('ragbench.pipelines.run_memory_benchmark'), 'run_memory_benchmark', lambda *args, **kwargs: {})
    captured = {}
    def build(benchmark, cfg, model, base_url, shared):
        captured.update(cfg['graphrag'])
        return object()
    monkeypatch.setattr(run_graphrag, 'build', build)
    assert run_graphrag.main(argv=[
        '--config', 'fake.yaml', '--benchmark', 'locomo', '--output-dir', str(tmp_path),
        '--embedding-base-url', 'http://127.0.0.1:8123/v1',
    ]) == 0
    assert captured['embedding_base_url'] == 'http://127.0.0.1:8123/v1'


def test_machine_config_overrides_graphrag_embedding_url(monkeypatch, tmp_path):
    user = tmp_path / 'user.yaml'
    user.write_text(yaml.safe_dump({'services': {'graphrag_embedding_base_url': 'http://127.0.0.1:8124/v1'}}))
    monkeypatch.setenv('RAGBENCH_USER_CONFIG', str(user))
    root = Path(__file__).resolve().parents[3]
    config = {'graphrag': {'embedding_base_url': 'http://127.0.0.1:7999/v1'}}
    resolved = _machine_config.apply_machine_overrides(config, root / 'configs/experiments/graphrag_rag.yaml', root)
    assert resolved['graphrag']['embedding_base_url'] == 'http://127.0.0.1:8124/v1'
