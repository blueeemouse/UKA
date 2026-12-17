import json
from types import SimpleNamespace

import pytest

from ragbench.core.types import Answer, Document, Sample, Trace
from ragbench.data import benchmark as data_benchmark
from ragbench.methods.common import classic_rag
from ragbench.methods.naive_rag import run_naive_rag_doc_qa as entry
from scripts.runners import _machine_config


@pytest.mark.parametrize(('benchmark', 'expected_indexes'), [('hotpotqa', 2), ('nq_rear', 1), ('msrs_story', 1)])
def test_naive_entry_runs_with_local_or_shared_corpus(benchmark, expected_indexes, tmp_path, monkeypatch):
    docs = [Document(doc_id='doc', text='evidence')]
    samples = [Sample(qid=f'q{i}', question='question', answers=['wrong', 'long answer'], context_docs=docs)
               for i in range(2)]

    class Retriever:
        def __init__(self): self.index_calls = []
        def index_documents(self, documents): self.index_calls.append(documents)

    class Method:
        def __init__(self): self.retriever = Retriever()
        def prepare_sample(self, sample): self.retriever.index_documents(sample.context_docs)
        def answer(self, query):
            return Answer('short'), Trace(retrieved_docs=docs, token_usage={}, extra={})

    class LLM:
        def complete(self, prompt, **kwargs):
            assert kwargs['max_tokens'] == 1024
            return SimpleNamespace(text='long answer', prompt_tokens=1, completion_tokens=1)

    method = Method()
    monkeypatch.setattr(data_benchmark, 'load_benchmark_samples', lambda *a, **kw: samples)
    monkeypatch.setattr(_machine_config, 'load_config_yaml', lambda path, root: (
        {'llm': {'hotpotqa_model': 'model', 'default_model': 'model', 'base_url': 'http://fake'},
         'embedder': {'model_name_or_path': 'embed'}, 'retrieval': {}, 'msrs_story': {'answer_max_tokens': 1024}}
        if str(path).endswith('experiment.yaml') else {'config': {}}
    ))
    monkeypatch.setattr(entry, 'build', lambda b, c, m, u, shared:
                        classic_rag.apply_long_answer_reader(method, LLM(), b, c))
    assert entry.main(['--config', str(tmp_path / 'experiment.yaml'), '--benchmark', benchmark,
                       '--output-dir', str(tmp_path), '--run-id', 'run']) == 0
    predictions = [json.loads(line) for line in (tmp_path / 'predictions/run.jsonl').read_text().splitlines()]
    assert len(method.retriever.index_calls) == expected_indexes
    assert len(predictions) == 2 and all(row['error'] is None for row in predictions)
    assert (tmp_path / 'logs/run.config.json').is_file()
    if benchmark == 'msrs_story':
        metrics = json.loads((tmp_path / 'metrics/run.json').read_text())
        assert metrics['long_form_reference_policy'] == 'best_rouge_l'
        assert metrics['long_form']['rouge_l'] == 1.0
