"""Explicit query-only adaptations of the installed official Local search engine.

Keep community/report selection at the requested level while optionally retaining
entities without community membership. No indexes or installed packages are edited.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pandas as pd


def query_local(workspace: Path, args, question: str):
    # GraphRAG's configuration loader changes the process working directory.
    # Resolve user paths first and restore cwd even when a query fails.
    original_cwd = Path.cwd()
    prompt_path = getattr(args, "local_search_prompt", None)
    prompt = Path(prompt_path).read_text() if prompt_path else None
    try:
        return _query_local(workspace.resolve(), args, question, prompt)
    finally:
        os.chdir(original_cwd)


def _query_local(workspace: Path, args, question: str, prompt: str | None):
    import graphrag.api.query as api
    from graphrag.config.load_config import load_config
    from graphrag.callbacks.noop_query_callbacks import NoopQueryCallbacks

    config = load_config(root_dir=workspace)
    # Resumed workspaces may still name the endpoint used during indexing.
    config.get_completion_model_config(config.local_search.completion_model_id).api_base = args.llm_base_url
    config.get_embedding_model_config(config.local_search.embedding_model_id).api_base = args.embed_base_url
    tables = {
        name: pd.read_parquet(workspace / "output" / f"{name}.parquet")
        for name in ("entities", "communities", "community_reports", "text_units", "relationships")
    }
    covariates = workspace / "output" / "covariates.parquet"
    if prompt is None:
        prompt = api.load_search_prompt(config.local_search.prompt)
    level = None if getattr(args, "include_unclustered_entities", False) else args.community_level
    context = {}

    def on_context(value):
        context.update(value)

    callback = NoopQueryCallbacks()
    callback.on_context = on_context
    engine = api.get_local_search_engine(
        config=config,
        reports=api.read_indexer_reports(tables["community_reports"], tables["communities"], args.community_level),
        text_units=api.read_indexer_text_units(tables["text_units"]),
        entities=api.read_indexer_entities(tables["entities"], tables["communities"], level),
        relationships=api.read_indexer_relationships(tables["relationships"]),
        covariates={"claims": api.read_indexer_covariates(pd.read_parquet(covariates)) if covariates.exists() else []},
        description_embedding_store=api.get_embedding_store(config.vector_store, api.entity_description_embedding),
        response_type=args.response_type,
        system_prompt=prompt,
        callbacks=[callback],
    )

    async def run():
        return "".join([chunk async for chunk in engine.stream_search(query=question)])

    return asyncio.run(run()), context


def serialize_context(context):
    """Retain actual table contents instead of pandas' abbreviated repr."""
    if isinstance(context, dict):
        return {key: serialize_context(value) for key, value in context.items()}
    if isinstance(context, pd.DataFrame):
        # pandas JSON handles numpy scalars and missing values.
        import json
        return json.loads(context.to_json(orient="records", force_ascii=False))
    return context
