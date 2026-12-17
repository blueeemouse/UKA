import json

import pytest

from scripts.eval import eval_llm_judge as judge


def test_all_benchmarks_use_unified_score():
    assert len(judge.BENCHMARKS) == 8
    for benchmark in judge.BENCHMARKS:
        config = judge.benchmark_config(benchmark)
        assert config['judge_protocol'] == 'unified_llm_score'
        assert config['evaluator'] == 'unified_llm_score_v1'
    assert judge.benchmark_config('locomo')['categories'] == {'1', '2', '3', '4'}
    with pytest.raises(ValueError):
        judge.benchmark_config('locomo', 'mem0')


def test_unified_scores_and_reference_modes():
    for raw in range(1, 6):
        result = judge._parse_unified_score(json.dumps({'score': raw}))
        assert result['raw_score_1_5'] == raw
        assert result['score_percent'] == (raw - 1) * 25
    row = {'question': 'Who?', 'gold_answers': ['Ada', 'Bob'], 'prediction': 'Ada'}
    assert 'Reference mode: alternative candidates' in judge._unified_prompt('hotpotqa', row)[1]['content']
    assert 'Reference mode: complementary' in judge._unified_prompt('msrs_story', row)[1]['content']


def test_judge_uses_unified_prompt_by_default(monkeypatch):
    captured = {}
    def fake_chat_text(**kwargs):
        captured.update(kwargs)
        return '{"score": 4, "reason": "correct"}', {}, None
    monkeypatch.setattr(judge, '_chat_text', fake_chat_text)
    row = {'question': 'Who?', 'gold_answers': ['Ada'], 'prediction': 'Ada'}
    for benchmark in judge.BENCHMARKS:
        result = judge._judge_one(0, row, benchmark=benchmark, url='http://judge', model='model',
                                  timeout=1, retries=0, max_tokens=128)
        assert result['judge']['score_percent'] == 75
        assert result['judge_protocol'] == 'unified_llm_score'
        assert captured['json_mode'] is True


def test_suite_rejects_old_protocol_manifest(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'scripts' / 'eval'))
    import run_llm_judge_suite as suite
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({'benchmark': 'locomo', 'judge_protocol': 'mem0',
                                'methods': [{'name': 'm', 'predictions': 'x'}]}))
    with pytest.raises(ValueError, match='no longer configurable'):
        suite._load_manifest(path)


def test_batch_runner_writes_unified_scores_and_zero_for_errors(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'scripts' / 'eval'))
    import run_llm_judge_suite as suite
    predictions = tmp_path / 'predictions.jsonl'
    rows = [{'qid': 'a', 'category': 1, 'question': 'Q?', 'gold_answers': ['A'], 'prediction': 'A'},
            {'qid': 'b', 'category': 2, 'question': 'Q?', 'gold_answers': ['A'], 'prediction': '', 'error': 'failed'},
            {'qid': 'c', 'category': 5, 'question': 'Q?', 'gold_answers': ['A'], 'prediction': 'A'}]
    predictions.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    def fake_judge(index, row, **kwargs):
        return {'index': index, 'category': row['category'], 'judge': {'score': 0.75, 'raw_score_1_5': 4, 'label': 'SCORE'}}
    monkeypatch.setattr(suite, '_judge_one', fake_judge)
    summary = suite._run_method({'benchmark': 'locomo'}, {'name': 'm', 'predictions': str(predictions)},
        output_dir=tmp_path / 'out', base_url='http://judge/v1', model='model', workers=1,
        timeout=1, retries=0, max_tokens=128, limit=None, include_errors=False, resume=False)
    assert summary['judge_protocol'] == 'unified_llm_score'
    assert summary['n_scored'] == 2
    assert summary['n_skipped_zero'] == 1
    assert summary['score_percent'] == 37.5
