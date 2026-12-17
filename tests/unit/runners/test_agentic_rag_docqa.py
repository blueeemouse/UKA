"""Exercise agentic RAG document-QA entries without model or dataset services."""
import json
import sys
from pathlib import Path

import pytest

import run
import scripts.runners.run_document_qa_memory as shared
from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer, Document, Sample, Trace
import importlib


@pytest.mark.parametrize('method_name,class_name', [('stepsearch', 'StepSearchRAG'), ('search_r1', 'SearchR1RAG'), ('reasonrag', 'ReasonRAG')])
@pytest.mark.parametrize('benchmark,expected_prepares', [('hotpotqa', 2), ('nq_rear', 1)])
def test_agentic_docqa_routes_and_runs_correct_scope(method_name, class_name, benchmark, expected_prepares, monkeypatch, tmp_path):
    runner, filename = run.RUNS[method_name, benchmark]
    assert runner == f'src/ragbench/methods/{method_name}/run_{method_name}_doc_qa.py'
    run_doc_qa = importlib.import_module(f'ragbench.methods.{method_name}.run_{method_name}_doc_qa')
    prepared = []

    class FakeStepSearch(RAGMethod):
        requires_shared_retriever = True

        def __init__(self, *, config, answer_llm, retriever):
            assert config.top_k == 3
            if method_name == 'reasonrag':
                assert config.answer_prompt_profile == 'short'
            assert answer_llm == 'llm'
            assert retriever == 'retriever'

        def prepare_sample(self, sample):
            prepared.append(sample.qid)

        def prepare_corpus(self, sample):
            self.prepare_sample(sample)

        def get_prepare_metadata(self):
            return {}

        def answer(self, query):
            return Answer('answer'), Trace()

    original_symbol = shared._symbol
    monkeypatch.setattr(shared, '_symbol', lambda name: FakeStepSearch if name.endswith(':' + class_name) else original_symbol(name))
    monkeypatch.setattr(shared, 'LocalVLLMClient', lambda **kw: 'llm')
    monkeypatch.setattr(shared, 'DenseRetriever', lambda **kw: 'retriever')
    docs = [Document(doc_id='d', text='evidence')]
    samples = [Sample(qid=f'q{i}', question='question', answers=['answer'], context_docs=docs) for i in range(2)]
    monkeypatch.setattr(shared, '_load_samples', lambda *args: samples)
    config = Path(run.ROOT / 'configs' / 'experiments' / filename)
    monkeypatch.setattr(sys, 'argv', ['run_doc_qa.py', '--config', str(config), '--output-dir', str(tmp_path), '--run-id', 'test'])
    assert run_doc_qa.main() == 0
    predictions = [json.loads(line) for line in (tmp_path / 'predictions/test.jsonl').read_text().splitlines()]
    assert [row['prediction'] for row in predictions] == ['answer', 'answer']
    assert len(prepared) == expected_prepares
