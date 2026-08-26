from __future__ import annotations

import json

import pytest

from ragbench.data.loaders.natural_questions import load_natural_questions


def test_nq_html_loader_matches_sample_local_paragraph_contract(tmp_path):
    pytest.importorskip("bs4")
    row = {
        "example_id": 123,
        "question_text": "Who wrote the book?",
        "document_title": "Example page",
        "document_url": "https://example.invalid/example",
        "document_html": (
            "<html><head><style>ignore</style></head><body>"
            "<nav>ignore navigation</nav>"
            "<h1>Example page</h1>"
            "<p>The answer appears in this sufficiently long paragraph.</p>"
            "<p>The answer appears in this sufficiently long paragraph.</p>"
            "<script>ignore script</script>"
            "</body></html>"
        ),
        "annotations": [{"short_answers": [{"start_byte": 0, "end_byte": 0}]}],
        "document_tokens": [],
        "long_answer_candidates": [],
    }
    path = tmp_path / "nq.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    samples = load_natural_questions(path, n_samples=1, skip_empty=False)

    assert len(samples) == 1
    assert samples[0].qid == "123"
    assert samples[0].metadata["dataset"] == "nq_html"
    assert samples[0].metadata["corpus_scope"] == "sample"
    # Main's loader removes duplicate paragraph text while preserving order.
    assert len(samples[0].context_docs) == 1
    assert all(document.title == "Example page" for document in samples[0].context_docs)
