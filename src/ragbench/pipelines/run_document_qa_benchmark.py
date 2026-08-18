"""Run a memory-method document-QA variant without touching memory benchmarks."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

from tqdm import tqdm

from ..core.method import RAGMethod
from ..core.types import Document, Query, Sample, Trace
from ..metrics.em_f1 import aggregate, best_score


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "__dict__"):
        return value.__dict__
    return str(value)


def _document_to_dict(document: Document) -> dict[str, Any]:
    return {
        "doc_id": document.doc_id,
        "title": document.title,
        "score": document.score,
        "text": document.text[:1000],
        "metadata": document.metadata,
    }


def run_document_qa_benchmark(
    method: RAGMethod,
    samples: Iterable[Sample],
    output_dir: str | Path,
    run_id: str,
    *,
    progress: bool = True,
) -> dict[str, Any]:
    """Prepare an isolated document memory per question and score EM/F1."""
    output = Path(output_dir)
    predictions_dir = output / "predictions"
    traces_dir = output / "traces"
    metrics_dir = output / "metrics"
    for directory in (predictions_dir, traces_dir, metrics_dir):
        directory.mkdir(parents=True, exist_ok=True)

    predictions_path = predictions_dir / f"{run_id}.jsonl"
    traces_path = traces_dir / f"{run_id}.jsonl"
    metrics_path = metrics_dir / f"{run_id}.json"
    em_scores: list[float] = []
    f1_scores: list[float] = []
    errors = 0
    t0 = time.perf_counter()
    sample_list = list(samples)

    with predictions_path.open("w", encoding="utf-8") as predictions_file, traces_path.open("w", encoding="utf-8") as traces_file:
        for sample in tqdm(sample_list, desc=run_id, disable=not progress):
            trace: Trace | None = None
            prediction = ""
            error: str | None = None
            try:
                method.prepare_sample(sample)
                query = Query(
                    qid=sample.qid,
                    question=sample.question,
                    metadata={**sample.metadata, "sample_id": sample.qid, "supporting_doc_ids": sample.supporting_doc_ids},
                )
                answer, trace = method.answer(query)
                prediction = answer.text
            except Exception as exc:
                error = repr(exc)
                errors += 1
            finally:
                cleanup = getattr(method, "cleanup_sample", None)
                if cleanup is not None:
                    try:
                        cleanup(sample)
                    except Exception:
                        pass

            em, f1 = best_score(prediction, sample.answers)
            em_scores.append(em)
            f1_scores.append(f1)
            predictions_file.write(json.dumps({
                "sample_id": sample.qid,
                "qid": sample.qid,
                "question": sample.question,
                "gold_answers": sample.answers,
                "prediction": prediction,
                "supporting_doc_ids": sample.supporting_doc_ids,
                "error": error,
                "em": em,
                "f1": f1,
            }, ensure_ascii=False) + "\n")
            if trace is not None:
                traces_file.write(json.dumps({
                    "sample_id": sample.qid,
                    "qid": sample.qid,
                    "retrieved_docs": [_document_to_dict(document) for document in trace.retrieved_docs],
                    "prompt": trace.prompt,
                    "raw_completion": trace.raw_completion,
                    "token_usage": trace.token_usage,
                    "latency_ms": trace.latency_ms,
                    "extra": trace.extra,
                }, ensure_ascii=False, default=_json_default) + "\n")

    metrics = {
        "run_id": run_id,
        "n_samples": len(sample_list),
        "n_errors": errors,
        "wall_clock_s": time.perf_counter() - t0,
        "qa": aggregate(em_scores, f1_scores),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics
