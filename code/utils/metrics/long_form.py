"""Long-form answer scoring against one or more references."""
from __future__ import annotations

import re
from typing import Any


def _metric_tokens(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().split()


def _lcs_len(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0] * (len(right) + 1)
        for index, other in enumerate(right, start=1):
            if token == other:
                current[index] = previous[index - 1] + 1
            else:
                current[index] = max(previous[index], current[index - 1])
        previous = current
    return previous[-1]


def _long_form_score(prediction: str, gold: str) -> dict[str, float]:
    prediction_tokens = _metric_tokens(prediction)
    gold_tokens = _metric_tokens(gold)
    if not prediction_tokens or not gold_tokens:
        exact = float(prediction_tokens == gold_tokens)
        return {
            "rouge_l": exact,
            "token_precision": exact,
            "token_recall": exact,
            "pred_tokens": float(len(prediction_tokens)),
            "gold_tokens": float(len(gold_tokens)),
        }
    lcs = _lcs_len(prediction_tokens, gold_tokens)
    precision = lcs / len(prediction_tokens)
    recall = lcs / len(gold_tokens)
    rouge_l = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "rouge_l": rouge_l,
        "token_precision": precision,
        "token_recall": recall,
        "pred_tokens": float(len(prediction_tokens)),
        "gold_tokens": float(len(gold_tokens)),
    }


def long_form_metrics(
    rows: list[dict[str, Any]], *, reference_policy: str = "first"
) -> dict[str, Any]:
    if reference_policy not in {"first", "best_rouge_l"}:
        raise ValueError(f"Unsupported long-form reference policy: {reference_policy}")
    keys = ("rouge_l", "token_precision", "token_recall", "pred_tokens", "gold_tokens")
    buckets: dict[str, dict[str, list[float]]] = {"overall": {key: [] for key in keys}}
    for row in rows:
        bucket = str(row.get("type") or "unknown")
        buckets.setdefault(bucket, {key: [] for key in keys})
        golds = row.get("gold_answers") or [""]
        if reference_policy == "first":
            golds = golds[:1]
        scores = [_long_form_score(str(row.get("prediction") or ""), str(g)) for g in golds]
        # Other descriptive fields are from the reference with maximum ROUGE-L.
        score = max(scores, key=lambda item: item["rouge_l"])
        for key in keys:
            buckets["overall"][key].append(score[key])
            buckets[bucket][key].append(score[key])

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "long_form_reference_policy": reference_policy,
        "long_form": {key: mean(values) for key, values in buckets["overall"].items()},
        "long_form_by_type": {
            bucket: {key: mean(values) for key, values in scores.items()}
            for bucket, scores in buckets.items()
            if bucket != "overall"
        },
    }
