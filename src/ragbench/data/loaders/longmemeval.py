from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragbench.core.types import Document, Sample


def _build_turns_and_docs(
    sample_id: str,
    haystack_sessions: list[list[dict[str, str]]],
    haystack_session_ids: list[str],
    haystack_dates: list[str],
) -> tuple[list[dict[str, Any]], list[Document]]:
    turns: list[dict[str, Any]] = []
    docs: list[Document] = []

    for session_index, (session_messages, session_id, session_date) in enumerate(
        zip(haystack_sessions, haystack_session_ids, haystack_dates, strict=False)
    ):
        for turn_index, msg in enumerate(session_messages):
            role = msg.get("role", "user")
            content = str(msg.get("content", "")).strip()
            if not content:
                continue

            turn_id = f"{sample_id}_{session_index}_{turn_index}"
            speaker = "User" if role == "user" else "Assistant"
            turn_record = {
                "turn_id": turn_id,
                "content": content,
                "speaker": speaker,
                "role": role,
                "session_id": session_id or f"session_{session_index}",
                "timestamp": session_date,
                "metadata": {},
            }
            turns.append(turn_record)
            docs.append(
                Document(
                    doc_id=turn_id,
                    text=f"{speaker}: {content}",
                    title=str(session_id or f"session_{session_index}"),
                    metadata={
                        "sample_id": sample_id,
                        "speaker": speaker,
                        "role": role,
                        "session_id": session_id,
                        "timestamp": session_date,
                    },
                )
            )

    return turns, docs


def load_longmemeval(
    path: str | Path,
    n_samples: int | None = None,
) -> list[Sample]:
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as file_obj:
        records = json.load(file_obj)

    if not isinstance(records, list):
        raise ValueError(f"Expected a list of records in {input_path}")

    if n_samples is not None:
        records = records[:n_samples]

    samples: list[Sample] = []
    for record in records:
        sample_id = str(record.get("question_id", ""))
        haystack_sessions = record.get("haystack_sessions", [])
        haystack_session_ids = record.get("haystack_session_ids", [])
        haystack_dates = record.get("haystack_dates", [])

        conversation_turns, context_docs = _build_turns_and_docs(
            sample_id, haystack_sessions, haystack_session_ids, haystack_dates
        )

        qa_item = {
            "qid": sample_id,
            "question": str(record.get("question", "")),
            "answers": [str(record.get("answer", ""))],
            "category": str(record.get("question_type", "")),
            "supporting_doc_ids": record.get("answer_session_ids", []),
            "metadata": {
                "question_date": record.get("question_date"),
                "question_type": record.get("question_type"),
            },
        }

        samples.append(
            Sample(
                qid=sample_id,
                question=str(record.get("question", "")),
                answers=[str(record.get("answer", ""))],
                context_docs=context_docs,
                metadata={"dataset": "longmemeval", "sample_id": sample_id},
                sample_id=sample_id,
                qa_items=[qa_item],
                conversation_turns=conversation_turns,
            )
        )

    return samples
