"""Optional subset filtering for reproducible latency benchmarking.

Activated ONLY when the environment variable ``UKA_SUBSET_MANIFEST`` points to a
JSON manifest (such as ``benchmark/latency_subset_100/manifest.json``). When
unset, all benchmark loaders return their full sample lists untouched.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from utils.core.types import Sample


@lru_cache(maxsize=4)
def _load_manifest(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.is_absolute():
        # Resolve relative to code/ root (parent of benchmark/)
        code_root = Path(__file__).resolve().parent.parent
        candidate = code_root / path
        if candidate.is_file():
            path = candidate
    return json.loads(path.read_text(encoding="utf-8"))


def apply_subset_filter(benchmark: str, samples: list[Sample]) -> list[Sample]:
    """Filter loaded samples to the canonical subset when UKA_SUBSET_MANIFEST is set."""
    manifest_path = os.environ.get("UKA_SUBSET_MANIFEST", "").strip()
    if not manifest_path:
        return samples
    manifest = _load_manifest(manifest_path)
    spec = (manifest.get("benchmarks") or {}).get(benchmark)
    if not spec:
        return samples

    per_conv = spec.get("per_conversation_qids")
    if per_conv is not None:
        from dataclasses import replace

        # Conversation-level benchmarks (locomo, mab_lme): preserve all
        # conversation turns/docs so prepare snapshots remain 100% compatible,
        # and filter each conversation's qa_items to the selected QIDs.
        filtered_convs: list[Sample] = []
        for sample in samples:
            conv_id = str(sample.sample_id or sample.qid)
            allowed = {str(q) for q in (per_conv.get(conv_id) or [])}
            if not allowed:
                continue
            filtered_qa = [qa for qa in sample.qa_items if str(qa.get("qid")) in allowed]
            filtered_convs.append(replace(sample, qa_items=filtered_qa))
        return filtered_convs

    allowed_qids = set(str(q) for q in (spec.get("qids") or []))
    if not allowed_qids:
        return samples
    return [sample for sample in samples if str(sample.qid) in allowed_qids]
