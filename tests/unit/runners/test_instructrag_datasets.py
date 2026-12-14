"""InstructRAG uses the common loaders and question-level conversation samples."""
import json

import pytest

from ragbench.methods.instructrag.run_instructrag import load


@pytest.mark.parametrize('benchmark,path_key,record,expected_id', [
    ('locomo', 'locomo', {
        'sample_id': 's', 'conversation': {'session_1': [{'speaker': 'A', 'text': 'Hello'}]},
        'qa': [{'question': 'Q1', 'answer': 'A1', 'category': 1},
               {'question': 'Q2', 'answer': 'A2', 'category': 2}],
    }, 's_q0'),
    ('mab-lme', 'mab_lme', {
        'sample_id': 's', 'conversation_turns': [{'role': 'user', 'content': 'Hello'}],
        'qa_items': [{'qid': 'q1', 'question': 'Q1', 'answers': ['A1']},
                     {'qid': 'q2', 'question': 'Q2', 'answers': ['A2']}],
    }, 's:q1'),
])
def test_common_loader_flattens_question_samples_and_honors_limit(tmp_path, benchmark, path_key, record, expected_id):
    path = tmp_path / 'data.json'
    path.write_text(json.dumps([record]) if benchmark == 'locomo' else json.dumps(record) + '\n')
    samples = load(benchmark, {path_key: str(path)}, n_samples=1)
    assert len(samples) == 1
    assert samples[0].qid == expected_id
    assert samples[0].question == 'Q1'
    assert samples[0].context_docs
    assert 'corpus_hash' not in samples[0].metadata
