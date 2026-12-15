"""Classic RAG routes HotpotQA through each method and the shared pipeline."""
import sys
from unittest.mock import MagicMock

import pytest

from ragbench.core.types import Sample
from scripts import run_rag


@pytest.mark.parametrize('method', ['naive_rag', 'rerank_rag', 'subquery_rag', 'adaptive_rag'])
def test_hotpotqa_defaults_to_fresh_retrieval(method, monkeypatch, tmp_path):
    sample = Sample(qid='q', question='question', answers=['answer'])
    monkeypatch.setattr(run_rag, '_dataset_samples', lambda *a, **kw: [sample])
    monkeypatch.setattr(run_rag, 'LocalVLLMClient', lambda **kw: 'fake-llm')
    pipeline = MagicMock()
    builder = MagicMock(return_value=object())
    monkeypatch.setattr(run_rag, 'run_method', pipeline)
    config = run_rag.ROOT / 'configs' / 'experiments' / f'{method}_docqa.yaml'
    monkeypatch.setattr(sys, 'argv', ['runner', '--config', str(config), '--benchmark', 'hotpotqa', '--output-dir', str(tmp_path), '--run-id', 'test'])
    assert run_rag.main(selected_method=method, method_builder=builder) == 0
    builder.assert_called_once()
    assert pipeline.call_args.args[0] is builder.return_value



def test_historical_reuse_option_is_rejected(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner", "--config", "unused.yaml", "--benchmark", "hotpotqa", "--retrieval-mode", "reuse"])
    with pytest.raises(SystemExit) as exc:
        run_rag.main(selected_method="naive_rag")
    assert exc.value.code == 2


@pytest.mark.parametrize('method', ['naive_rag', 'rerank_rag', 'subquery_rag', 'adaptive_rag'])
@pytest.mark.parametrize('benchmark,expected_indexes', [('hotpotqa', 2), ('nq_rear', 1)])
def test_classic_pipeline_runs_method_with_correct_corpus_scope(
    method, benchmark, expected_indexes, monkeypatch, tmp_path
):
    """Exercise actual method and pipeline with fake model, embeddings and reranker."""
    import json
    from types import SimpleNamespace
    from ragbench.core.types import Document
    from ragbench.retrievers import dense, reranker

    docs = [Document(doc_id='evidence', text='Evidence for the answer.')]
    samples = [Sample(qid=f'q{i}', question=f'Question {i}?', answers=['answer'],
                      context_docs=docs) for i in range(2)]
    instances = []

    class FakeRetriever:
        def __init__(self, *args, **kwargs):
            self.index_calls = []
            self.queries = []
            instances.append(self)

        def index_documents(self, documents):
            self.index_calls.append(documents)
            self.documents = documents

        def search(self, query, top_k):
            self.queries.append(query)
            return self.documents[:top_k]

    class FakeReranker:
        def __init__(self, *args, **kwargs):
            pass

        def rerank(self, query, documents, top_k):
            return documents[:top_k]

    class FakeLLM:
        def complete(self, prompt, *, system, **kwargs):
            if 'question decomposition assistant' in system:
                text = '["subquery one", "subquery two"]'
            elif 'question complexity classifier' in system:
                text = 'moderate'
            else:
                text = 'answer'
            return SimpleNamespace(text=text, prompt_tokens=1, completion_tokens=1)

    monkeypatch.setattr(dense, 'DenseRetriever', FakeRetriever)
    monkeypatch.setattr(reranker, 'CrossEncoderReranker', FakeReranker)
    monkeypatch.setattr(run_rag, 'LocalVLLMClient', lambda **kwargs: FakeLLM())
    monkeypatch.setattr(run_rag, '_dataset_samples', lambda *args, **kwargs: samples)
    config = run_rag.ROOT / 'configs' / 'experiments' / f'{method}_docqa.yaml'
    monkeypatch.setattr(sys, 'argv', ['runner', '--config', str(config), '--benchmark', benchmark,
                                     '--output-dir', str(tmp_path), '--run-id', 'test'])
    assert run_rag.main(selected_method=method) == 0
    assert len(instances[0].index_calls) == expected_indexes
    assert len(instances[0].queries) == (4 if method == 'subquery_rag' else 2)
    predictions = [json.loads(line) for line in (tmp_path / 'predictions/test.jsonl').read_text().splitlines()]
    traces = [json.loads(line) for line in (tmp_path / 'traces/test.jsonl').read_text().splitlines()]
    assert [row['prediction'] for row in predictions] == ['answer', 'answer']
    assert all(row['error'] is None for row in predictions)
    assert all(row['retrieved_docs'][0]['doc_id'] == 'evidence' for row in traces)
