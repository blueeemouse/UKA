"""MSRS-Story uses the historical RAT and GraphRAG long-answer protocols."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from ragbench.core.types import Answer, Document, Query, Trace
from ragbench.methods.graphrag import run_graphrag
from ragbench.methods.rat import run_rat


def test_rat_msrs_summarizes_its_retrieved_evidence():
    trace = Trace(retrieved_docs=[Document('d', 'evidence', title='title')],
                  token_usage={'prompt_tokens': 3, 'completion_tokens': 2})
    method = SimpleNamespace(
        answer=MagicMock(return_value=(Answer('draft'), trace)),
        llm=SimpleNamespace(complete=MagicMock(return_value=SimpleNamespace(
            text='long answer', prompt_tokens=5, completion_tokens=7))),
    )
    run_rat.prepare(method, 'msrs_story', 'model')
    answer, result = method.answer(Query('q', 'question'))
    assert answer.text == 'long answer'
    assert result.extra['intermediate_answer'] == 'draft'
    assert result.extra['final_reader'] == 'shared-summary-reader'
    assert result.token_usage == {'prompt_tokens': 8, 'completion_tokens': 9}
    args, kwargs = method.llm.complete.call_args
    assert 'title\nevidence' in args[0]
    assert kwargs['max_tokens'] == 1024
    assert 'summary' in kwargs['system']


def test_graphrag_selects_long_prompt_only_for_msrs(monkeypatch):
    from ragbench.methods.graphrag import graphrag_ms
    from ragbench.llm import local_vllm

    monkeypatch.setattr(local_vllm, 'LocalVLLMClient', lambda **kwargs: 'llm')
    monkeypatch.setattr(graphrag_ms, 'MicrosoftGraphRAG', lambda **kwargs: kwargs['config'])
    config = {'graphrag': {'local_search_prompt': 'short.txt', 'answer_max_tokens': 128,
                            'msrs_story_local_search_prompt': 'long.txt',
                            'msrs_story_response_type': 'A detailed summary',
                            'msrs_story_answer_max_tokens': 1024},
              'embedding': {'model_name_or_path': 'embedding'}}
    msrs = run_graphrag.build('msrs_story', config, 'model', 'url', True)
    hotpot = run_graphrag.build('hotpotqa', config, 'model', 'url', False)
    assert (msrs.local_search_prompt, msrs.response_type, msrs.answer_max_tokens) == (
        'long.txt', 'A detailed summary', 1024)
    assert (hotpot.local_search_prompt, hotpot.answer_max_tokens) == ('short.txt', 128)


def test_advanced_runner_chunks_msrs_shared_corpus(monkeypatch, tmp_path):
    from scripts import _benchmark_runner
    from ragbench.core.types import Sample
    from ragbench.data.loaders import msrs

    doc = Document('chapter', 'a' * 2000, title='chapter')
    samples = [Sample('q', 'question', ['answer'], context_docs=[doc])]
    monkeypatch.setattr(_benchmark_runner, '_yaml', lambda path: {
        'config': {'loader': 'msrs_story', 'root': str(tmp_path)}
    })
    monkeypatch.setattr(msrs, 'load_msrs_story', lambda **kwargs: samples)
    loaded = _benchmark_runner._load_samples('msrs_story', 1, chunk_msrs=True)
    assert len(loaded[0].context_docs) == 2
    assert all(len(chunk.text) <= 1800 for chunk in loaded[0].context_docs)
