from __future__ import annotations

import json

from ragbench.data.loaders.nq_rear import load_nq_rear


def test_nq_rear_loader_keeps_shared_corpus_and_maps_supporting_contexts(tmp_path):
    questions_path = tmp_path / "nq_rear.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "question": "Who wrote the book?",
                    "reference": ["Jane Doe"],
                    "contexts": [
                        {"title": "Example page", "text": "Jane Doe wrote it.", "is_supporting": True},
                        {"title": "Other page", "text": "Distractor.", "is_supporting": False},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    corpus_path = tmp_path / "nq_rear_corpus.json"
    corpus_path.write_text(
        json.dumps(
            [
                {"idx": 7, "title": "Example page", "text": "Jane Doe wrote it."},
                {"idx": 8, "title": "Other page", "text": "Distractor."},
            ]
        ),
        encoding="utf-8",
    )

    samples = load_nq_rear(questions_path, corpus_path)

    assert len(samples) == 1
    assert samples[0].qid == "nq-rear-0000"
    assert samples[0].answers == ["Jane Doe"]
    assert samples[0].supporting_doc_ids == ["7"]
    assert samples[0].metadata["dataset"] == "nq_rear"
    assert samples[0].metadata["supporting_context_count"] == 1
    assert len(samples[0].context_docs) == 2
