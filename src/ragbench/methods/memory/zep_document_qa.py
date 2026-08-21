"""Async Graphiti helpers for the isolated Zep Document-QA variant."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from ._run_zep_async import create_graphiti, extract_docs, search_ctx
from .document_qa import DOCUMENT_QA_ANSWER_PROMPT, DOCUMENT_QA_SYSTEM_PROMPT, render_ingest_document

DOCUMENT_SOURCE_DESCRIPTION = (
    "Reference document for factual question answering. This source is not a "
    "conversation and contains no user or assistant identity."
)
DOCUMENT_EXTRACTION_INSTRUCTIONS = (
    "Extract only entities, relations, dates, quantities, and atomic facts explicitly "
    "supported by this reference document. Do not infer user preferences, intentions, "
    "assistant identity, or unstated relationships."
)


async def process_document_qa_sample(sample, graphiti, answer_client, pred_file, trace_file, llm_model: str, answer_max_tokens: int):
    from graphiti_core.nodes import EpisodeType

    sample_id = sample.sample_id or sample.qid
    # Graphiti requires a datetime. Sources are coeval so loader order never denotes recency.
    reference_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    t0 = time.perf_counter()
    add_calls, add_failures = 0, []
    for document in sample.context_docs:
        if not document.text.strip():
            continue
        try:
            await graphiti.add_episode(
                name=f"Document {document.doc_id}",
                episode_body=render_ingest_document(document),
                source=EpisodeType.text,
                source_description=DOCUMENT_SOURCE_DESCRIPTION,
                reference_time=reference_time,
                group_id=sample_id,
                custom_extraction_instructions=DOCUMENT_EXTRACTION_INSTRUCTIONS,
            )
            add_calls += 1
        except Exception as exc:
            add_failures.append({"source_id": document.doc_id, "error": str(exc)})

    search_t0 = time.perf_counter()
    results = await graphiti.search_(sample.question, group_ids=[sample_id])
    search_ms = (time.perf_counter() - search_t0) * 1000.0
    context = search_ctx(results)
    docs = extract_docs(results)
    episode_groups = [
        [name[len("Document "):]]
        for episode in (getattr(results, "episodes", []) or [])
        for name in [str(getattr(episode, "name", ""))]
        if name.startswith("Document ")
    ]
    prompt = DOCUMENT_QA_ANSWER_PROMPT.format(context=context or "No retrieved documents.", question=sample.question)
    pred, error, usage = "", None, {"prompt_tokens": 0, "completion_tokens": 0}
    llm_t0 = time.perf_counter()
    try:
        response = await answer_client.chat.completions.create(
            model=llm_model,
            messages=[{"role": "system", "content": DOCUMENT_QA_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            max_tokens=answer_max_tokens,
            temperature=0.0,
        )
        pred = str(response.choices[0].message.content or "").strip()
        if response.usage:
            usage = {"prompt_tokens": response.usage.prompt_tokens or 0, "completion_tokens": response.usage.completion_tokens or 0}
    except Exception as exc:
        error = str(exc)
    llm_ms = (time.perf_counter() - llm_t0) * 1000.0
    extra = {
        "input_mode": "document_qa", "prepare_latency_ms": (search_t0 - t0) * 1000.0,
        "add_episode_call_count": add_calls, "add_episode_failures": add_failures,
        "search_latency_ms": search_ms, "llm_latency_ms": llm_ms,
        "episode_source_id_groups": episode_groups,
        "n_edges": len(getattr(results, "edges", []) or []), "n_nodes": len(getattr(results, "nodes", []) or []),
        "n_episodes": len(getattr(results, "episodes", []) or []), "n_communities": len(getattr(results, "communities", []) or []),
        "zep_episode_type": "text", "zep_reference_time": reference_time.isoformat(),
    }
    pred_file.write(json.dumps({"sample_id": sample_id, "qid": sample.qid, "question": sample.question, "gold_answers": sample.answers, "supporting_doc_ids": sample.supporting_doc_ids, "prediction": pred, "error": error}, ensure_ascii=False) + "\n")
    trace_file.write(json.dumps({"sample_id": sample_id, "qid": sample.qid, "retrieved_docs": docs, "prompt": prompt, "raw_completion": pred, "token_usage": usage, "latency_ms": (time.perf_counter()-t0)*1000.0, "extra": extra}, ensure_ascii=False) + "\n")
    pred_file.flush(); trace_file.flush()
    return usage


async def async_run_document_qa(samples, method_config: dict[str, Any], output_dir, run_id: str):
    from openai import AsyncOpenAI
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("predictions", "traces", "metrics"):
        (output_dir / name).mkdir(exist_ok=True)
    graphiti = create_graphiti(method_config)
    client = AsyncOpenAI(api_key="EMPTY", base_url=str(method_config["memory_llm_base_url"]).rstrip("/"))
    model = str(method_config["memory_llm_model"])
    t0 = time.perf_counter(); prompt_tokens = completion_tokens = errors = 0
    with (output_dir/"predictions"/f"{run_id}.jsonl").open("w") as pf, (output_dir/"traces"/f"{run_id}.jsonl").open("w") as tf:
        for index, sample in enumerate(samples, 1):
            print(f"[{index}/{len(samples)}] {sample.qid}...", end=" ", flush=True)
            try:
                usage = await process_document_qa_sample(sample, graphiti, client, pf, tf, model, int(method_config.get("answer_max_tokens", 128)))
                prompt_tokens += usage["prompt_tokens"]; completion_tokens += usage["completion_tokens"]
                print("done")
            except Exception as exc:
                errors += 1; print(f"ERROR: {exc}")
    await graphiti.close()
    metrics = {"run_id": run_id, "n_samples": len(samples), "n_questions": len(samples), "errors": errors, "wall_clock_s": time.perf_counter()-t0, "prompt_tokens_total": prompt_tokens, "completion_tokens_total": completion_tokens}
    (output_dir/"metrics"/f"{run_id}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
