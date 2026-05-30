"""Lightweight lexical metrics for memory benchmarks.

These metrics follow the LOCOMO evaluation style used by MemOS and
Memory-in-the-LLM-Era: lowercase, NLTK tokenization, and set-based F1.
"""

from __future__ import annotations

from typing import Iterable

import nltk


def tokenize(text: str) -> list[str]:
    """Tokenize text for memory benchmark lexical metrics.

    This intentionally does not fall back to another tokenizer. If NLTK data is
    missing, the caller should install/download the required resources so runs do
    not silently mix metric variants.
    """

    return nltk.word_tokenize(str(text).lower())


def exact_match(prediction: str, gold: str) -> float:
    return float(str(prediction).strip().lower() == str(gold).strip().lower())


def lexical_f1(prediction: str, gold: str) -> float:
    pred_set = set(tokenize(prediction))
    gold_set = set(tokenize(gold))

    if not pred_set or not gold_set:
        return 0.0

    overlap = len(pred_set.intersection(gold_set))
    precision = overlap / len(pred_set)
    recall = overlap / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def best_score(prediction: str, golds: Iterable[str]) -> tuple[float, float]:
    best_exact_match = 0.0
    best_lexical_f1 = 0.0
    for gold in golds:
        best_exact_match = max(best_exact_match, exact_match(prediction, gold))
        best_lexical_f1 = max(best_lexical_f1, lexical_f1(prediction, gold))
    return best_exact_match, best_lexical_f1


def aggregate(exact_match_list: list[float], lexical_f1_list: list[float]) -> dict[str, float]:
    n = max(1, len(exact_match_list))
    return {
        "exact_match": sum(exact_match_list) / n,
        "lexical_f1": sum(lexical_f1_list) / n,
        "n": float(n),
    }
