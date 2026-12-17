"""Check method-specific DocQA dispatch without model or dataset services."""
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import run
import scripts.runners.run_document_qa_memory as memory_runner
from ragbench.core.types import Document, Sample


@pytest.mark.parametrize('name,family', [
    ('amem', 'amem'), ('mem0', 'mem0'), ('mem0_g', 'mem0_g'),
    ('rsr', 'rsr'), ('rsr_truncate', 'rsr_truncate'), ('memorybank', 'memorybank'),
    ('ssr', 'ssr'), ('memgpt', 'memgpt'), ('memochat', 'memochat'),
    ('memoryos', 'memoryos'), ('magma', 'magma'), ('memory_r2', 'memory_r2'),
    ('naive_rag', 'naive_rag'), ('rerank_rag', 'rerank_rag'),
    ('subquery_rag', 'subquery_rag'), ('adaptive_rag', 'adaptive_rag'),
    ('reasonrag', 'reasonrag'), ('search_r1', 'search_r1'), ('stepsearch', 'stepsearch'),
])
def test_registry_selects_method_entry(name, family):
    runner, config = run.RUNS[name, 'hotpotqa']
    assert runner == f'src/ragbench/methods/{family}/run_{family}_doc_qa.py'
    assert (run.ROOT / runner).is_file()
    assert (run.ROOT / 'configs/experiments' / config).is_file()


@pytest.mark.parametrize('family', [
    'amem', 'mem0', 'mem0_g', 'rsr', 'rsr_truncate', 'ssr', 'memorybank', 'memgpt', 'memochat', 'memoryos', 'magma', 'memory_r2',
])
def test_memory_entry_builds_method_and_uses_shared_pipeline(family, monkeypatch, tmp_path):
    entry = importlib.import_module(f'ragbench.methods.{family}.run_{family}_doc_qa')

    @dataclass
    class Config:
        method_name: str = 'fake'

    class Method:
        def __init__(self, *, config, answer_llm):
            self.config, self.answer_llm = config, answer_llm

    payloads = {
        'method': {'name': 'fake', 'class': 'fake:Method', 'config_class': 'fake:Config', 'config': {}},
        'dataset': {'name': 'hotpotqa', 'config': {'loader': 'hotpotqa'}},
        'llm': {'config': {}},
    }
    monkeypatch.setattr(memory_runner, '_load_yaml', lambda path: {'method': 'method', 'dataset': 'dataset', 'llm': 'llm'})
    monkeypatch.setattr(memory_runner, '_load_ref', lambda section: payloads[section])
    monkeypatch.setattr(memory_runner, '_symbol', lambda name: Config if name.endswith(':Config') else Method)
    monkeypatch.setattr(memory_runner, '_load_samples', lambda *a: [Sample(qid='q', question='?', answers=['a'], context_docs=[Document('d', 'text')])])
    monkeypatch.setattr(memory_runner, 'LocalVLLMClient', lambda **kwargs: 'fake-llm')
    pipeline = MagicMock(return_value={'n': 1})
    monkeypatch.setattr(memory_runner, 'run_document_qa_benchmark', pipeline)
    monkeypatch.setattr(sys, 'argv', ['run_doc_qa.py', '--config', 'unused.yaml', '--output-dir', str(tmp_path), '--run-id', 'test'])
    assert entry.main() == 0
    method = pipeline.call_args.args[0]
    assert isinstance(method, Method)
    assert isinstance(method.config, Config)
    assert method.answer_llm == 'fake-llm'


@pytest.mark.parametrize('family', ['naive_rag', 'rerank_rag', 'subquery_rag', 'adaptive_rag'])
def test_classic_entry_builds_own_method(family, monkeypatch):
    entry = importlib.import_module(f'ragbench.methods.{family}.run_{family}_doc_qa')
    module = importlib.import_module(f'ragbench.methods.{family}.{family}')
    clsname = {'naive_rag': 'NaiveRAG', 'rerank_rag': 'RerankRAG',
               'subquery_rag': 'SubQueryRAG', 'adaptive_rag': 'AdaptiveRAG'}[family]
    monkeypatch.setattr(module, clsname, MagicMock(return_value='method'))
    monkeypatch.setattr('ragbench.retrievers.dense.DenseRetriever', MagicMock(return_value='retriever'))
    monkeypatch.setattr('ragbench.retrievers.reranker.CrossEncoderReranker', MagicMock(return_value='reranker'))
    settings = {'top_k': 3, 'max_tokens': 128, 'reranker_model': 'model',
                'retrieve_top_k': 10, 'rerank_top_k': 3, 'multi_step_max_steps': 2}
    assert entry.build_method('fake-llm', 'embedding', settings) == 'method'
    assert getattr(module, clsname).call_count == 1


@pytest.mark.parametrize('runner', ['run_mem0_doc_qa.py', 'run_mem0_locomo.py', 'run_mem0_mab_lme.py'])
def test_mem0_entry_does_not_shadow_third_party_package(runner):
    import os
    import subprocess

    script = run.ROOT / 'src/ragbench/methods/mem0' / runner
    code = (
        'import importlib.util, pathlib, runpy, sys; '
        'p = pathlib.Path(sys.argv[1]); sys.path.insert(0, str(p.parent)); '
        'runpy.run_path(str(p), run_name="test_entry"); '
        'print(importlib.util.find_spec("mem0").origin)'
    )
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(run.ROOT / 'third_party/mem0'), str(run.ROOT / 'src')])
    result = subprocess.run([sys.executable, '-c', code, str(script)], env=env,
                            check=True, text=True, capture_output=True)
    assert Path(result.stdout.strip()).resolve() == (run.ROOT / 'third_party/mem0/mem0/__init__.py').resolve()


def test_amem_default_snapshot_mode_is_string():
    import yaml

    for filename in ('amem.yaml', 'amem_docqa.yaml'):
        config = yaml.safe_load((run.ROOT / 'configs/methods' / filename).read_text())
        assert config['config']['memory_snapshot_mode'] == 'off'
