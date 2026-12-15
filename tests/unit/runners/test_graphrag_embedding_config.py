"""GraphRAG receives the configured local embedding service endpoint."""
from pathlib import Path

import yaml

from scripts import _benchmark_runner, _machine_config
from ragbench.core.types import Sample


def test_graphrag_cli_passes_embedding_url_to_builder(monkeypatch, tmp_path):
    config = {'llm': {'model': 'fake', 'base_url': 'http://llm/v1'},
              'embedding': {'model_name_or_path': 'model'}, 'graphrag': {}}
    monkeypatch.setattr(_benchmark_runner, '_yaml', lambda path: config)
    monkeypatch.setattr(_benchmark_runner, '_load_samples', lambda *args, **kwargs: [Sample('q', 'q', ['a'])])
    monkeypatch.setattr(_benchmark_runner, 'run_memory_benchmark', lambda *args, **kwargs: {})
    captured = {}
    def build(benchmark, cfg, model, base_url, shared):
        captured.update(cfg['graphrag'])
        return object()
    assert _benchmark_runner.main('graphrag', build, argv=[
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
