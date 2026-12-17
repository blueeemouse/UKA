"""Classic RAG routes HotpotQA through each method and the shared pipeline."""
import sys
from unittest.mock import MagicMock

import pytest

from ragbench.core.types import Sample
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
from ragbench.data import benchmark as benchmark_data
from importlib import import_module
pipeline_module = import_module("ragbench.pipelines.run_method")


@pytest.mark.parametrize('method', ['naive_rag', 'rerank_rag', 'subquery_rag', 'adaptive_rag'])
def test_hotpotqa_defaults_to_fresh_retrieval(method, monkeypatch, tmp_path):
    sample = Sample(qid='q', question='question', answers=['answer'])
    monkeypatch.setattr(benchmark_data, 'load_benchmark_samples', lambda *a, **kw: [sample])
    from ragbench.llm import local_vllm
    monkeypatch.setattr(local_vllm, 'LocalVLLMClient', lambda **kw: 'fake-llm')
    pipeline = MagicMock()
    builder = MagicMock(return_value=object())
    monkeypatch.setattr(pipeline_module, 'run_method', pipeline)
    config = ROOT / 'configs' / 'experiments' / f'{method}_docqa.yaml'
    monkeypatch.setattr(sys, 'argv', ['runner', '--config', str(config), '--benchmark', 'hotpotqa', '--output-dir', str(tmp_path), '--run-id', 'test'])
    entry = import_module(f"ragbench.methods.{method}.run_{method}_doc_qa")
    monkeypatch.setattr(entry, 'build_method', builder)
    assert entry.main() == 0
    builder.assert_called_once()
    assert pipeline.call_args.args[0] is builder.return_value



def test_historical_reuse_option_is_rejected(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner", "--config", "unused.yaml", "--benchmark", "hotpotqa", "--retrieval-mode", "reuse"])
    with pytest.raises(SystemExit) as exc:
        import_module("ragbench.methods.naive_rag.run_naive_rag_doc_qa").main()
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
    from ragbench.llm import local_vllm
    monkeypatch.setattr(local_vllm, 'LocalVLLMClient', lambda **kwargs: FakeLLM())
    monkeypatch.setattr(benchmark_data, 'load_benchmark_samples', lambda *args, **kwargs: samples)
    config = ROOT / 'configs' / 'experiments' / f'{method}_docqa.yaml'
    monkeypatch.setattr(sys, 'argv', ['runner', '--config', str(config), '--benchmark', benchmark,
                                     '--output-dir', str(tmp_path), '--run-id', 'test'])
    assert import_module(f"ragbench.methods.{method}.run_{method}_doc_qa").main() == 0
    assert len(instances[0].index_calls) == expected_indexes
    assert len(instances[0].queries) == (4 if method == 'subquery_rag' else 2)
    predictions = [json.loads(line) for line in (tmp_path / 'predictions/test.jsonl').read_text().splitlines()]
    traces = [json.loads(line) for line in (tmp_path / 'traces/test.jsonl').read_text().splitlines()]
    assert [row['prediction'] for row in predictions] == ['answer', 'answer']
    assert all(row['error'] is None for row in predictions)
    assert all(row['retrieved_docs'][0]['doc_id'] == 'evidence' for row in traces)


@pytest.mark.parametrize('method_name', ['naive_rag', 'rerank_rag', 'subquery_rag', 'adaptive_rag'])
def test_msrs_retains_shared_index_and_long_answer(method_name, monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from ragbench.core.types import Answer, Document, Trace

    class Retriever:
        def __init__(self):
            self.indexed = []
        def index_documents(self, docs):
            self.indexed.append(docs)

    class Method:
        def __init__(self):
            self.retriever = Retriever()
        def answer(self, query):
            return Answer('short'), Trace(retrieved_docs=[Document(doc_id='d', text='evidence')],
                                           token_usage={'prompt_tokens': 1, 'completion_tokens': 1}, extra={})

    class LLM:
        def complete(self, prompt, **kwargs):
            assert kwargs['max_tokens'] == 1024
            return SimpleNamespace(text='long answer', prompt_tokens=2, completion_tokens=2)

    sample = Sample(qid='q', question='Q?', answers=['wrong', 'long answer'],
                    context_docs=[Document(doc_id='d', text='evidence')])
    from ragbench.llm import local_vllm
    monkeypatch.setattr(local_vllm, 'LocalVLLMClient', lambda **kw: LLM())
    monkeypatch.setattr(benchmark_data, 'load_benchmark_samples', lambda *a, **kw: [sample])
    instance = Method()
    config = ROOT / 'configs' / 'experiments' / f'{method_name}_docqa.yaml'
    monkeypatch.setattr(sys, 'argv', ['runner', '--config', str(config), '--benchmark', 'msrs_story',
                                     '--output-dir', str(tmp_path), '--run-id', 'msrs'])
    entry = import_module(f"ragbench.methods.{method_name}.run_{method_name}_doc_qa")
    monkeypatch.setattr(entry, 'build_method', lambda *a: instance)
    assert entry.main() == 0
    assert len(instance.retriever.indexed) == 1
    prediction = json.loads((tmp_path / 'predictions/msrs.jsonl').read_text().splitlines()[0])
    metrics = json.loads((tmp_path / 'metrics/msrs.json').read_text())
    assert prediction['prediction'] == 'long answer'
    assert metrics['long_form_reference_policy'] == 'best_rouge_l'
    assert metrics['long_form']['rouge_l'] == 1.0


def test_naive_method_entry_builds_its_own_adapter(monkeypatch):
    from types import SimpleNamespace
    from ragbench.core.types import Answer, Document, Query, Trace
    from ragbench.llm import local_vllm
    from ragbench.methods.naive_rag import run_naive_rag_doc_qa as entry

    class FakeLLM:
        def __init__(self, **kwargs):
            self.options = kwargs
        def complete(self, prompt, **kwargs):
            assert kwargs['max_tokens'] == 1024
            return SimpleNamespace(text='summary', prompt_tokens=2, completion_tokens=3)

    class FakeMethod:
        def answer(self, query):
            return Answer('short'), Trace(retrieved_docs=[Document(doc_id='d', text='evidence')],
                                          token_usage={}, extra={})

    monkeypatch.setattr(local_vllm, 'LocalVLLMClient', FakeLLM)
    built = []
    def fake_builder(llm, embed_model, settings):
        built.append((llm, embed_model, settings))
        return FakeMethod()
    monkeypatch.setattr(entry, 'build_method', fake_builder)
    config = {'embedder': {'model_name_or_path': 'embed'}, 'retrieval': {'top_k': 5},
              'msrs_story': {'answer_max_tokens': 1024}}
    method = entry.build('msrs_story', config, 'model', 'http://llm/v1', True)
    answer, trace = method.answer(Query(qid='q', question='What happened?'))
    assert answer.text == 'summary'
    assert trace.extra['intermediate_answer'] == 'short'
    assert built[0][0].options == {'model': 'model', 'base_url': 'http://llm/v1'}
    assert built[0][1:] == ('embed', {'top_k': 5})
