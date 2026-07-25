"""Microsoft GraphRAG adapter for sample-local memory indexing.

Index and graph construction are delegated to the Microsoft GraphRAG CLI.
The query path mirrors the hybrid path used by the main branch: lexical
source-document selection is combined with entities and relationships from the
sample-local parquet outputs, then the framework answer LLM produces the final
answer and trace.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ...core.method import RAGMethod
from ...core.types import Answer, Document, Query, Sample, Trace
from ...llm.base import LLMClient


DEFAULT_PROMPT_DIR = "/raid5/zhiyangli/CompareMethod/MS-GraphRAG/prompts"
DEFAULT_EMBEDDING_BASE_URL = "http://localhost:7999/v1"
DEFAULT_SYSTEM_PROMPT = (
    "Answer the question using only the provided source documents and graph facts. "
    "Some source documents are distractors. Satisfy all constraints in the question "
    "before choosing an answer, especially bridge questions that require linking "
    "two facts across documents. Treat source documents as primary evidence and "
    "graph facts as secondary evidence. For bridge questions, first identify the "
    "intermediate entity from the clue document, then answer the requested property "
    "of that same entity. Do not answer with a distractor document title that merely "
    "matches the requested property words but is not linked to the clue entity. "
    "Return only the concise final answer."
)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "i", "if", "in", "is", "it", "me", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "who", "why", "with", "you",
}


@dataclass
class GraphRAGConfig:
    method_name: str = "graphrag_ms"
    workspace_root: str = "/raid5/zhiyangli/LLM-KnowledgeArena-Results/graphrag-workspaces"
    dataset_name: str = "memory"
    run_id: str = "manual"
    prompt_dir: str = DEFAULT_PROMPT_DIR
    graphrag_bin: str | None = None
    index_method: str = "fast"
    skip_community_reports: bool = True
    query_method: str = "hybrid"
    sync_ms_input: bool = False
    chunk_size: int = 600
    chunk_overlap: int = 80
    graphrag_llm_model: str | None = None
    graphrag_llm_base_url: str | None = None
    graphrag_llm_api_key: str = "EMPTY"
    graphrag_llm_max_tokens: int = 512
    graphrag_llm_timeout: int = 120
    embedding_model: str = "/raid5/zhiyangli/models/all-MiniLM-L6-v2"
    embedding_base_url: str = DEFAULT_EMBEDDING_BASE_URL
    embedding_api_key: str = "EMPTY"
    answer_max_tokens: int = 128
    temperature: float = 0.0
    community_level: int = 2
    response_type: str = "Single Short Answer"
    hybrid_max_docs: int = 12
    hybrid_max_entities: int = 40
    hybrid_max_relationships: int = 20
    hybrid_context_chars: int = 14000
    index_timeout: int | None = None
    keep_runtime: bool = True
    nltk_data: str | None = None


def _safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value[:160] or "sample"


def _json_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if hasattr(value, "tolist"):
        result = value.tolist()
        return result if isinstance(result, list) else [result]
    return [value]


def _tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in _STOPWORDS
    }


def _select_hybrid_docs(docs: list[Document], question: str, limit: int) -> list[Document]:
    if not docs or limit <= 0:
        return []
    q_tokens = _tokens(question)
    ranked: list[tuple[int, int, Document]] = []
    for position, doc in enumerate(docs):
        overlap = len(q_tokens & _tokens(f"{doc.title or ''} {doc.text}"))
        ranked.append((overlap, -position, doc))
    ranked_docs = [doc for _, _, doc in sorted(ranked, reverse=True)]
    title_to_doc = {
        str(doc.title or doc.doc_id).lower(): doc
        for doc in docs if str(doc.title or doc.doc_id).strip()
    }
    selected: list[Document] = []
    selected_ids: set[int] = set()

    def add(doc: Document) -> None:
        if id(doc) not in selected_ids and len(selected) < limit:
            selected.append(doc)
            selected_ids.add(id(doc))

    bridge_like = not _is_yes_no_question(question)
    seed_docs = ranked_docs[:2] if bridge_like else ranked_docs
    for doc in seed_docs:
        if len(selected) >= limit:
            break
        add(doc)
        for title, linked_doc in title_to_doc.items():
            if len(selected) >= limit:
                break
            if title and linked_doc is not doc and title in doc.text.lower():
                add(linked_doc)
    minimum = min(3, len(docs), max(limit, 0))
    if not bridge_like or len(selected) < minimum:
        for doc in ranked_docs:
            if len(selected) >= limit or (bridge_like and len(selected) >= minimum):
                break
            add(doc)
    return selected


def _is_yes_no_question(question: str) -> bool:
    first = question.strip().split(maxsplit=1)[0].lower() if question.strip() else ""
    return first in {
        "are", "is", "was", "were", "do", "does", "did", "can", "could",
        "would", "should", "has", "have", "had",
    }


def _parse_source_ids(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    text = str(value)
    matches = re.findall(r"Document ID:\s*([^\n]+)", text)
    return matches or ([text] if text.strip() else [])


def _row_value(row: Any, name: str, default: Any = None) -> Any:
    try:
        value = row[name]
    except (KeyError, TypeError):
        return default
    return default if value is None else value


class GraphRAGContext:
    """Lazy reader for parquet outputs generated by GraphRAG."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.tables: dict[str, Any] = {}
        self._load_tables()

    def _load_tables(self) -> None:
        try:
            import pandas as pd
        except ImportError:
            return
        for name in ("text_units", "entities", "relationships", "community_reports"):
            path = self.output_dir / f"{name}.parquet"
            if path.exists():
                self.tables[name] = pd.read_parquet(path)
        self.entity_lookup = {
            str(row.get("id")): row
            for row in self._rows("entities")
        }
        self.relationship_lookup = {
            str(row.get("id")): row
            for row in self._rows("relationships")
        }
        self.text_unit_lookup = {
            str(row.get("id")): row
            for row in self._rows("text_units")
        }
        self.text_units_by_qid: dict[str, list[dict[str, Any]]] = {}
        for row in self._rows("text_units"):
            for qid in re.findall(r"Source question id:\s*([^\s]+)", str(row.get("text", ""))):
                self.text_units_by_qid.setdefault(qid, []).append(row)

    def _rows(self, name: str) -> list[Any]:
        table = self.tables.get(name)
        return [] if table is None else list(table.to_dict(orient="records"))

    def source_document_ids(self, text_unit_ids: Any) -> list[str]:
        source_ids: list[str] = []
        for text_unit_id in _as_list(text_unit_ids):
            row = self.text_unit_lookup.get(str(text_unit_id))
            if row is not None:
                source_ids.extend(_parse_source_ids(row.get("text")))
        return list(dict.fromkeys(source_ids))

    def subgraph(
        self,
        qid: str,
        selected_titles: set[str],
        *,
        max_entities: int,
        max_relationships: int,
    ) -> dict[str, Any]:
        units = self.text_units_by_qid.get(qid, [])
        if not units and selected_titles:
            units = [
                row for row in self._rows("text_units")
                if any(title in str(row.get("text", "")).lower() for title in selected_titles)
            ]
        if selected_titles:
            units = [
                row for row in units
                if any(title in str(row.get("text", "")).lower() for title in selected_titles)
            ]
        entity_ids: list[str] = []
        relationship_ids: list[str] = []
        for row in units:
            entity_ids.extend(str(x) for x in _as_list(_row_value(row, "entity_ids")) if x)
            relationship_ids.extend(str(x) for x in _as_list(_row_value(row, "relationship_ids")) if x)
        entity_ids = list(dict.fromkeys(entity_ids))
        relationship_ids = list(dict.fromkeys(relationship_ids))
        entities = [self.entity_lookup[item] for item in entity_ids if item in self.entity_lookup]
        relationships = [
            self.relationship_lookup[item] for item in relationship_ids if item in self.relationship_lookup
        ]
        return {
            "text_units": units,
            "entities": entities[:max_entities],
            "relationships": relationships[:max_relationships],
        }


def _format_hybrid_context(
    sample: Sample,
    question: str,
    graph: GraphRAGContext,
    config: GraphRAGConfig,
) -> tuple[str, list[Document], dict[str, Any]]:
    selected_docs = _select_hybrid_docs(sample.context_docs, question, config.hybrid_max_docs)
    selected_titles = {
        str(doc.title or doc.doc_id).lower()
        for doc in selected_docs if str(doc.title or doc.doc_id).strip()
    }
    subgraph = graph.subgraph(
        sample.qid,
        selected_titles,
        max_entities=config.hybrid_max_entities,
        max_relationships=config.hybrid_max_relationships,
    )
    sections: list[str] = ["Source documents for the current question:"]
    retrieved: list[Document] = []
    for index, doc in enumerate(selected_docs, start=1):
        sections.append(
            f"[Doc {index}] Title: {doc.title or doc.doc_id}\n"
            f"Document ID: {doc.doc_id}\n"
            f"Source question id: {sample.qid}\n"
            f"{doc.text.strip()}"
        )
        retrieved.append(Document(
            doc_id=doc.doc_id,
            text=doc.text,
            title=doc.title,
            score=doc.score,
            metadata={**doc.metadata, "retrieval_kind": "source_document"},
        ))
    sections.append("Graph entities from this question's text units:")
    entity_ids: list[str] = []
    entity_source_ids: dict[str, list[str]] = {}
    for row in subgraph["entities"]:
        entity_id = str(_row_value(row, "id", _row_value(row, "title", "")))
        name = str(_row_value(row, "title", _row_value(row, "name", entity_id)))
        entity_type = str(_row_value(row, "type", ""))
        description = str(_row_value(row, "description", ""))
        source_ids = graph.source_document_ids(_row_value(row, "text_unit_ids"))
        entity_ids.append(entity_id)
        entity_source_ids[entity_id] = source_ids
        sections.append(f"- {name} ({entity_type}): {description}".strip())
        retrieved.append(Document(
            doc_id=f"graph_entity:{entity_id}",
            text=f"{name}: {description}",
            title=name,
            metadata={"retrieval_kind": "graph_entity", "graph_id": entity_id, "source_ids": source_ids},
        ))
    sections.append("Graph relationships from this question's text units:")
    relationship_ids: list[str] = []
    relationship_source_ids: dict[str, list[str]] = {}
    for row in subgraph["relationships"]:
        relationship_id = str(_row_value(row, "id", ""))
        subject = str(_row_value(row, "source", _row_value(row, "subject", "")))
        target = str(_row_value(row, "target", _row_value(row, "object", "")))
        description = str(_row_value(row, "description", ""))
        source_ids = graph.source_document_ids(_row_value(row, "text_unit_ids"))
        relationship_ids.append(relationship_id)
        relationship_source_ids[relationship_id] = source_ids
        sections.append(f"- {subject} -> {target}: {description}")
        retrieved.append(Document(
            doc_id=f"graph_relationship:{relationship_id}",
            text=f"{subject} -> {target}: {description}",
            title=relationship_id,
            metadata={"retrieval_kind": "graph_relationship", "graph_id": relationship_id, "source_ids": source_ids},
        ))
    meta = {
        "query_method": config.query_method,
        "selected_source_doc_ids": [doc.doc_id for doc in selected_docs],
        "graph_entity_ids": entity_ids,
        "graph_relationship_ids": relationship_ids,
        "retrieved_source_id_groups": {
            "source_documents": [doc.doc_id for doc in selected_docs],
            "entities": entity_source_ids,
            "relationships": relationship_source_ids,
        },
    }
    return "\n\n".join(sections)[: config.hybrid_context_chars], retrieved, meta


class MicrosoftGraphRAG(RAGMethod):
    name = "graphrag_ms"
    requires_corpus_index = False

    def __init__(self, answer_llm: LLMClient, config: GraphRAGConfig | None = None) -> None:
        self.answer_llm = answer_llm
        self.config = config or GraphRAGConfig()
        if self.config.query_method != "hybrid":
            raise ValueError("The migrated adapter currently requires query_method=hybrid")
        self._sample: Sample | None = None
        self._workspace: Path | None = None
        self._graph: GraphRAGContext | None = None
        self._prepare_meta: dict[str, Any] = {}

    def _workspace_for_sample(self, sample: Sample) -> Path:
        root = Path(self.config.workspace_root)
        if not root.is_absolute():
            root = Path.cwd() / root
        sample_key = _safe_name(sample.sample_id or sample.qid)
        return root / _safe_name(self.config.dataset_name) / _safe_name(self.config.run_id) / "samples" / sample_key

    def _index_payload(self, sample: Sample) -> dict[str, Any]:
        return {
            "schema": 1,
            "sample_id": sample.sample_id or sample.qid,
            "documents": [{"doc_id": d.doc_id, "title": d.title, "text": d.text} for d in sample.context_docs],
            "index_method": self.config.index_method,
            "skip_community_reports": self.config.skip_community_reports,
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "embedding_model": self.config.embedding_model,
        }

    def _write_input(self, sample: Sample, workspace: Path) -> None:
        input_dir = workspace / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        records: list[dict[str, Any]] = []
        for index, doc in enumerate(sample.context_docs):
            source_doc_id = f"{index:06d}"
            lines.append(
                "=== SOURCE DOCUMENT START ===\n"
                f"Source document id: {source_doc_id}\n"
                f"Source question id: {sample.qid}\n"
                f"Document ID: {doc.doc_id}\n"
                f"Title: {doc.title or doc.doc_id}\n\n"
                f"{doc.text}\n"
                "=== SOURCE DOCUMENT END ===\n"
            )
            records.append({
                "source_doc_id": source_doc_id, "qid": sample.qid,
                "doc_id": doc.doc_id, "title": doc.title, "text": doc.text,
                "sample_id": sample.sample_id or sample.qid,
            })
        corpus_path = input_dir / f"{_safe_name(self.config.dataset_name)}_external_knowledge.txt"
        corpus_path.write_text(
            f"Dataset: {self.config.dataset_name}\n"
            f"Sample count: 1\n"
            f"External knowledge document count: {len(records)}\n\n"
            + "\n".join(lines),
            encoding="utf-8",
        )
        (input_dir / "source_documents.jsonl").write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        (workspace / "qid_to_source_docs.json").write_text(
            json.dumps({sample.qid: [f"{i:06d}" for i, _ in enumerate(sample.context_docs)]}, indent=2),
            encoding="utf-8",
        )

    def _settings(self) -> dict[str, Any]:
        llm_model = self.config.graphrag_llm_model or getattr(self.answer_llm, "model", None)
        llm_base_url = self.config.graphrag_llm_base_url or getattr(self.answer_llm, "base_url", None)
        llm_common = {
            "type": "litellm", "model_provider": "openai", "model": llm_model,
            "auth_method": "api_key", "api_key": self.config.graphrag_llm_api_key,
            "api_base": llm_base_url,
            "call_args": {
                "temperature": 0.0,
                "max_tokens": self.config.graphrag_llm_max_tokens,
                "timeout": self.config.graphrag_llm_timeout,
            },
            "retry": {"type": "exponential_backoff", "max_attempts": 1},
        }
        embed_common = {
            "type": "litellm", "model_provider": "openai",
            "model": self.config.embedding_model, "auth_method": "api_key",
            "api_key": self.config.embedding_api_key, "api_base": self.config.embedding_base_url,
            "retry": {"type": "exponential_backoff", "max_attempts": 3},
        }
        settings = {
            "completion_models": {"default_completion_model": llm_common},
            "embedding_models": {"default_embedding_model": embed_common},
            "input": {"type": "text"},
            "concurrent_requests": 4,
            "chunking": {
                "type": "tokens", "size": self.config.chunk_size,
                "overlap": self.config.chunk_overlap, "encoding_model": "cl100k_base",
            },
            "input_storage": {"type": "file", "base_dir": "input"},
            "output_storage": {"type": "file", "base_dir": "output"},
            "reporting": {"type": "file", "base_dir": "logs"},
            "cache": {"type": "json", "storage": {"type": "file", "base_dir": "cache"}},
            "vector_store": {"type": "lancedb", "db_uri": "output/lancedb"},
            "embed_text": {"embedding_model_id": "default_embedding_model"},
            "extract_graph": {
                "completion_model_id": "default_completion_model",
                "prompt": "prompts/extract_graph.txt",
                "entity_types": ["organization", "person", "geo", "event"],
                "max_gleanings": 1,
            },
            "summarize_descriptions": {
                "completion_model_id": "default_completion_model",
                "prompt": "prompts/summarize_descriptions.txt",
                "max_length": 500,
            },
            "extract_graph_nlp": {"text_analyzer": {"extractor_type": "regex_english"}},
            "cluster_graph": {"max_cluster_size": 50},
            "prune_graph": {"min_node_freq": 2, "min_node_degree": 1, "lcc_only": False},
            "extract_claims": {"enabled": False},
            "community_reports": {
                "completion_model_id": "default_completion_model",
                "graph_prompt": "prompts/community_report_graph.txt",
                "text_prompt": "prompts/community_report_text.txt",
                "max_length": 512,
                "max_input_length": 1500,
            },
            "workflows": [
                "load_input_documents",
                "create_base_text_units",
                "create_final_documents",
                "extract_graph_nlp",
                "prune_graph",
                "finalize_graph",
                "create_communities",
                "create_final_text_units",
                "generate_text_embeddings",
            ] if self.config.skip_community_reports else None,
            "snapshots": {"graphml": False, "embeddings": False},
            "local_search": {
                "completion_model_id": "default_completion_model",
                "embedding_model_id": "default_embedding_model",
                "prompt": "prompts/local_search_system_prompt.txt",
            },
            "global_search": {
                "completion_model_id": "default_completion_model",
                "map_prompt": "prompts/global_search_map_system_prompt.txt",
                "reduce_prompt": "prompts/global_search_reduce_system_prompt.txt",
                "knowledge_prompt": "prompts/global_search_knowledge_system_prompt.txt",
            },
            "basic_search": {
                "completion_model_id": "default_completion_model",
                "embedding_model_id": "default_embedding_model",
                "prompt": "prompts/basic_search_system_prompt.txt",
            },
        }
        if self.config.skip_community_reports:
            settings["embed_text"]["names"] = ["text_unit_text", "entity_description"]
        return settings

    def _copy_prompts(self, workspace: Path) -> None:
        source = Path(self.config.prompt_dir)
        if source.exists():
            target = workspace / "prompts"
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)

    def _index_command(self, workspace: Path) -> list[str]:
        executable = self.config.graphrag_bin
        if not executable:
            executable = shutil.which("graphrag") or str(Path(sys.executable).with_name("graphrag"))
        return [executable, "index", "--root", str(workspace), "--method", self.config.index_method]

    def _build_index(self, workspace: Path) -> None:
        env = os.environ.copy()
        nltk_paths = [
            str(Path.cwd() / "workspaces" / "nltk_data"),
            "/raid5/zhiyangli/nltk_data",
            "/raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data",
        ]
        if self.config.nltk_data:
            nltk_paths.insert(0, self.config.nltk_data)
        if env.get("NLTK_DATA"):
            nltk_paths.append(env["NLTK_DATA"])
        env["NLTK_DATA"] = os.pathsep.join(nltk_paths)
        completed = subprocess.run(
            self._index_command(workspace), cwd=workspace, env=env, check=False,
            text=True, capture_output=True, timeout=self.config.index_timeout,
        )
        (workspace / "logs").mkdir(exist_ok=True)
        (workspace / "logs" / "index.stdout.log").write_text(completed.stdout or "", encoding="utf-8")
        (workspace / "logs" / "index.stderr.log").write_text(completed.stderr or "", encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(
                f"GraphRAG index failed with code {completed.returncode}; "
                f"see {workspace / 'logs' / 'index.stderr.log'}"
            )

    def _index_ready(self, workspace: Path, fingerprint: str) -> bool:
        manifest_path = workspace / "manifest.json"
        output = workspace / "output"
        required = ("text_units.parquet", "entities.parquet", "relationships.parquet")
        if not manifest_path.exists() or not all((output / name).exists() for name in required):
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return manifest.get("index_complete") is True and manifest.get("index_fingerprint") == fingerprint

    def prepare_sample(self, sample: Sample) -> None:
        if not sample.context_docs:
            raise ValueError(f"GraphRAG requires context_docs for sample {sample.qid}")
        workspace = self._workspace_for_sample(sample)
        workspace.mkdir(parents=True, exist_ok=True)
        run_root = workspace.parent.parent
        run_root.mkdir(parents=True, exist_ok=True)
        run_manifest = run_root / "run_manifest.json"
        if not run_manifest.exists():
            run_manifest.write_text(
                json.dumps({
                    "dataset": self.config.dataset_name,
                    "run_id": self.config.run_id,
                    "index_method": self.config.index_method,
                    "query_method": self.config.query_method,
                    "sync_ms_input": self.config.sync_ms_input,
                }, indent=2),
                encoding="utf-8",
            )
        fingerprint = _json_hash(self._index_payload(sample))
        started = time.perf_counter()
        reused = self._index_ready(workspace, fingerprint)
        if not reused:
            for name in ("output", "cache", "logs"):
                path = workspace / name
                if path.exists():
                    shutil.rmtree(path)
            self._write_input(sample, workspace)
            self._copy_prompts(workspace)
            (workspace / "settings.yaml").write_text(
                yaml.safe_dump(self._settings(), sort_keys=False), encoding="utf-8"
            )
            (workspace / ".env").write_text(
                f"GRAPHRAG_API_KEY={self.config.graphrag_llm_api_key}\n"
                f"GRAPHRAG_API_BASE={self.config.graphrag_llm_base_url or getattr(self.answer_llm, 'base_url', '')}\n",
                encoding="utf-8",
            )
            self._build_index(workspace)
            (workspace / "manifest.json").write_text(
                json.dumps({
                    "index_complete": True, "index_fingerprint": fingerprint,
                    "sample_id": sample.sample_id or sample.qid, "qid": sample.qid,
                    "document_ids": [d.doc_id for d in sample.context_docs],
                    "index_method": self.config.index_method, "query_method": self.config.query_method,
                    "sync_ms_input": self.config.sync_ms_input,
                    "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }, indent=2),
                encoding="utf-8",
            )
        self._sample = sample
        self._workspace = workspace
        self._graph = GraphRAGContext(workspace / "output")
        self._prepare_meta = {
            "workspace": str(workspace), "index_reused": reused,
            "index_fingerprint": fingerprint,
            "index_latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "index_method": self.config.index_method,
            "skip_community_reports": self.config.skip_community_reports,
            "sync_ms_input": self.config.sync_ms_input,
        }

    def answer(self, query: Query) -> tuple[Answer, Trace]:
        if self._sample is None or self._graph is None:
            raise RuntimeError("prepare_sample must be called before answer")
        started = time.perf_counter()
        context, retrieved, retrieval_meta = _format_hybrid_context(
            self._sample, query.question, self._graph, self.config
        )
        answer_format = (
            "This is a yes/no question. Return exactly yes or no."
            if _is_yes_no_question(query.question)
            else (
                "This is not a yes/no question. Return the requested entity, title, "
                "date, number, or phrase. Do not return yes, no, or a distractor that "
                "matches only one part of the question."
            )
        )
        prompt = f"{answer_format}\n\nContext:\n{context}\n\nQuestion: {query.question}\n\nAnswer:"
        response = self.answer_llm.complete(
            prompt, system=DEFAULT_SYSTEM_PROMPT,
            max_tokens=self.config.answer_max_tokens, temperature=self.config.temperature,
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        trace = Trace(
            retrieved_docs=retrieved, prompt=prompt, raw_completion=response.text,
            token_usage={"prompt_tokens": response.prompt_tokens, "completion_tokens": response.completion_tokens},
            latency_ms=latency_ms,
            extra={
                **self._prepare_meta, **retrieval_meta,
                "sample_id": self._sample.sample_id or self._sample.qid,
                "answer_latency_ms": latency_ms,
                "answer_max_tokens": self.config.answer_max_tokens,
                "temperature": self.config.temperature,
            },
        )
        return Answer(response.text, metadata={"sample_id": self._sample.sample_id or self._sample.qid}), trace
