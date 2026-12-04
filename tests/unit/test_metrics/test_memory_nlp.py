from __future__ import annotations

import sys
import types

from ragbench.metrics import memory_nlp
import pytest


class _FakeF1:
    def item(self) -> float:
        return 0.75


class _FakeBERTScorer:
    initializations = 0
    calls: list[tuple[list[str], list[str], bool]] = []

    def __init__(self, *, lang: str, rescale_with_baseline: bool) -> None:
        assert lang == "en"
        assert rescale_with_baseline is True
        type(self).initializations += 1

    def score(self, candidates: list[str], references: list[str], *, verbose: bool):
        type(self).calls.append((candidates, references, verbose))
        return None, None, _FakeF1()


def test_bert_score_metrics_reuses_one_scorer(monkeypatch) -> None:
    fake_module = types.ModuleType("bert_score")
    fake_module.BERTScorer = _FakeBERTScorer
    monkeypatch.setitem(sys.modules, "bert_score", fake_module)
    monkeypatch.setattr(memory_nlp, "_bert_scorer", None)
    _FakeBERTScorer.initializations = 0
    _FakeBERTScorer.calls = []

    assert memory_nlp.bert_score_metrics("prediction one", "gold one") == {"bert_f1": 0.75}
    assert memory_nlp.bert_score_metrics("prediction two", "gold two") == {"bert_f1": 0.75}

    assert _FakeBERTScorer.initializations == 1
    assert _FakeBERTScorer.calls == [
        (["gold one"], ["prediction one"], False),
        (["gold two"], ["prediction two"], False),
    ]


def test_memory_lexical_em_f1_uses_normalized_count_based_qa(monkeypatch):
    monkeypatch.setattr(memory_nlp, "_tokenize", lambda text: text.lower().split())
    monkeypatch.setattr(memory_nlp, "meteor_score", lambda *args: 0.0)
    metrics = memory_nlp.lexical_metrics("Red red!", "red")
    assert metrics["exact_match"] == 0.0
    assert metrics["f1"] == pytest.approx(2 / 3)


def test_memory_em_f1_selects_best_reference_independently_of_semantics(monkeypatch):
    monkeypatch.setattr(memory_nlp, "lexical_metrics", lambda prediction, gold: {"exact_match": 0.0, "f1": 0.0})
    monkeypatch.setattr(memory_nlp, "semantic_metrics", lambda prediction, gold, model: {"similarity": 1.0 if gold == "other" else 0.0})
    monkeypatch.setattr(memory_nlp, "bert_score_metrics", lambda prediction, gold: {})
    result = memory_nlp.score_prediction("The red", ["red", "other"], include_lexical=True,
                                         include_semantic=True, semantic_model="fake")
    assert result["best_gold"] == "other"
    assert result["lexical"]["exact_match"] == 1.0
    assert result["lexical"]["f1"] == 1.0
