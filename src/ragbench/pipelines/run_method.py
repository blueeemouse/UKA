"""Run a RAGMethod over a list of Samples; write predictions, traces, metrics."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

from tqdm import tqdm

from ..core.method import RAGMethod
from ..core.types import Document, Sample
from ..metrics.em_f1 import aggregate, best_score


def _doc_to_dict(d: Document) -> dict[str, Any]:
    return {
        "doc_id": d.doc_id,
        "title": d.title,
        "score": d.score,
        "text": d.text[:1000],  # cap to keep traces readable
    }


def _json_default(o: Any) -> Any:
    if is_dataclass(o):
        return asdict(o)
    if hasattr(o, "__dict__"):
        return o.__dict__
    return str(o)


def run_method(
    method: RAGMethod,
    samples: Iterable[Sample],
    output_dir: str | Path,
    run_id: str,
    *,
    save_traces: bool = True,
    progress: bool = True,
) -> dict[str, Any]:
    """Iterate samples, call ``method.answer`` per sample, persist outputs.

    Returns the aggregated metrics dict.
    """
    output_dir = Path(output_dir)
    predictions_dir = output_dir / "predictions"
    metrics_dir = output_dir / "metrics"
    traces_dir = output_dir / "traces"
    for d in (predictions_dir, metrics_dir, traces_dir):
        d.mkdir(parents=True, exist_ok=True)

    pred_path = predictions_dir / f"{run_id}.jsonl"
    trace_path = traces_dir / f"{run_id}.jsonl"
    metric_path = metrics_dir / f"{run_id}.json"

    em_list: list[float] = []
    f1_list: list[float] = []
    latencies: list[float] = []
    prompt_toks_total = 0
    completion_toks_total = 0
    n_seen = 0

    samples_list = list(samples)  # materialize once for the progress bar
    iterator = tqdm(samples_list, desc=run_id, disable=not progress)

    t0 = time.perf_counter()
    with pred_path.open("w") as fpred, trace_path.open("w") as ftrace:
        for sample in iterator:
            method.prepare_sample(sample)
            query = sample.to_query()
            try:
                answer, trace = method.answer(query)
                pred_text = answer.text
                error = None
            except Exception as e:
                pred_text = ""
                trace = None
                error = repr(e)

            em, f1 = best_score(pred_text, sample.answers)
            em_list.append(em)
            f1_list.append(f1)
            if trace is not None and trace.latency_ms is not None:
                latencies.append(trace.latency_ms)
                prompt_toks_total += int(trace.token_usage.get("prompt_tokens", 0) or 0)
                completion_toks_total += int(
                    trace.token_usage.get("completion_tokens", 0) or 0
                )
            n_seen += 1

            pred_record = {
                "qid": sample.qid,
                "question": sample.question,
                "gold_answers": sample.answers,
                "prediction": pred_text,
                "em": em,
                "f1": f1,
                "level": sample.metadata.get("level"),
                "type": sample.metadata.get("type"),
                "error": error,
            }
            fpred.write(json.dumps(pred_record, ensure_ascii=False) + "\n")

            if save_traces and trace is not None:
                trace_record = {
                    "qid": sample.qid,
                    "retrieved_docs": [_doc_to_dict(d) for d in trace.retrieved_docs],
                    "prompt": trace.prompt,
                    "raw_completion": trace.raw_completion,
                    "token_usage": trace.token_usage,
                    "latency_ms": trace.latency_ms,
                    "extra": trace.extra,
                }
                ftrace.write(json.dumps(trace_record, ensure_ascii=False, default=_json_default) + "\n")

    wall_s = time.perf_counter() - t0

    metrics = aggregate(em_list, f1_list)
    metrics.update(
        {
            "wall_clock_s": wall_s,
            "avg_latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
            "prompt_tokens_total": prompt_toks_total,
            "completion_tokens_total": completion_toks_total,
            "run_id": run_id,
        }
    )
    metric_path.write_text(json.dumps(metrics, indent=2))
    return metrics
