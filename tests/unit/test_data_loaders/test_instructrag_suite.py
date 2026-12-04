import hashlib
import json

import pytest

from ragbench.data.instructrag_suite import load


def test_locomo_suite_preserves_scope_and_corpus_identity(tmp_path):
    path = tmp_path / "locomo.json"
    path.write_text(json.dumps([{
        "sample_id": "s1",
        "conversation": {"session_1_date_time": "2023-01-01",
                         "session_1": [{"speaker": "A", "dia_id": "d1", "text": "Hello"}]},
        "qa": [{"question": "Q1", "answer": "A1", "category": 1},
               {"question": "Q2", "answer": "A2", "category": 2},
               {"question": "ignored", "answer": "x", "category": 5}],
    }]))
    samples = load("locomo", {"locomo": str(path)}, n_samples=2)
    assert [s.qid for s in samples] == ["s1_q0", "s1_q1"]
    assert samples[0].context_docs is samples[1].context_docs
    docs = [(d.doc_id, d.title, d.text) for d in samples[0].context_docs]
    expected = hashlib.sha256(json.dumps(docs, ensure_ascii=False).encode()).hexdigest()
    assert all(s.metadata["corpus_hash"] == expected for s in samples)
    assert all(s.metadata["corpus_scope"] == "conversation-local" for s in samples)


def test_missing_dataset_path_reports_key():
    with pytest.raises(ValueError, match="Missing dataset path 'locomo'"):
        load("locomo", {}, n_samples=1)
