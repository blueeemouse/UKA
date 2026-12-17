"""Load conversation benchmark samples through the dataset YAML's loader."""

from __future__ import annotations

import importlib
from typing import Any


def load_conversation_samples(
    dataset_payload: dict[str, Any], dataset_config: dict[str, Any]
) -> list[Any]:
    """Load samples using the configured ``module:function`` loader reference."""
    loader_ref = dataset_payload.get("loader")
    if not isinstance(loader_ref, str) or ":" not in loader_ref:
        raise ValueError(
            "Conversation dataset config must define loader as 'module:function'"
        )
    module_name, function_name = loader_ref.split(":", 1)
    loader = getattr(importlib.import_module(module_name), function_name)
    samples = loader(**dataset_config)
    return list(samples)
