"""Build a temporary config tree with machine-local overrides applied."""
from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml


def _merge_dict(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_dict(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def _set_existing_path_fields(payload: dict[str, Any], value: Any) -> None:
    config = payload.setdefault("config", {})
    if isinstance(value, str):
        config["path"] = value
    elif isinstance(value, dict):
        _merge_dict(config, value)
    else:
        raise ValueError("dataset path overrides must be strings or mappings")


def _patch_dataset(payload: dict[str, Any], override: Any) -> None:
    _set_existing_path_fields(payload, override)


def _resolve_dataset_paths(value: Any, data_root: str | None, *, in_dataset_map: bool = False) -> Any:
    if isinstance(value, dict):
        return {key: _resolve_dataset_paths(child, data_root, in_dataset_map=True)
                for key, child in value.items()}
    if isinstance(value, list):
        return [_resolve_dataset_paths(child, data_root, in_dataset_map=in_dataset_map)
                for child in value]
    if isinstance(value, str) and in_dataset_map and data_root and not Path(value).is_absolute():
        return str(Path(data_root).expanduser() / value)
    return value


def _resolve_under(root: str | None, value: Any) -> Any:
    if isinstance(value, str) and root and not Path(value).expanduser().is_absolute():
        return str(Path(root).expanduser() / value)
    return value


def _rebase_machine_paths(value: Any, roots: dict[str, Any]) -> None:
    replacements = (
        ("/raid5/zhiyangli/LLM-KnowledgeArena-Results", roots.get("output_dir")),
        ("/raid5/lhz/LLM-KnowledgeArena-Results", roots.get("output_dir")),
        ("/raid5/zhiyangli/benchmark", roots.get("data_root")),
        ("/raid5/zhiyangli/model", roots.get("model_root")),
        ("./results", roots.get("output_dir")),
        ("results", roots.get("output_dir")),
        ("./data/benchmark", roots.get("data_root")),
        ("data/benchmark", roots.get("data_root")),
        ("./models", roots.get("model_root")),
        ("models", roots.get("model_root")),
    )
    if isinstance(value, dict):
        for key, child in list(value.items()):
            if isinstance(child, str):
                for source, destination in replacements:
                    if destination and (child == source or child.startswith(source + "/")):
                        suffix = child[len(source):].lstrip("/")
                        value[key] = str(Path(destination).expanduser() / suffix)
                        break
            else:
                _rebase_machine_paths(child, roots)
    elif isinstance(value, list):
        for child in value:
            _rebase_machine_paths(child, roots)


def _patch_tree(config_root: Path, machine: dict[str, Any]) -> None:
    paths = machine.get("paths", {}) or {}
    models = copy.deepcopy(machine.get("models", {}) or {})
    services = machine.get("services", {}) or {}
    devices = machine.get("devices", {}) or {}
    datasets = machine.get("datasets", {}) or {}
    artifacts = copy.deepcopy(machine.get("artifacts", {}) or {})
    method_services = services.get("methods", {}) or {}
    method_models = models.get("methods", {}) or {}

    for key in ("embedding", "reranker", "tokenizer"):
        if models.get(key):
            models[key] = _resolve_under(paths.get("model_root"), models[key])
    models["checkpoints"] = {
        key: _resolve_under(paths.get("model_root"), value)
        for key, value in (models.get("checkpoints", {}) or {}).items()
    }
    for key in ("raptor_cache_dir", "raptor_numba_cache_dir",
                "raptor_tiktoken_cache_dir", "graphrag_workspace_root",
                "memory_state_dir", "nltk_data_dir"):
        if artifacts.get(key):
            artifacts[key] = _resolve_under(paths.get("output_dir"), artifacts[key])
    if artifacts.get("hf_cache_dir"):
        artifacts["hf_cache_dir"] = _resolve_under(paths.get("model_root"), artifacts["hf_cache_dir"])
    manifests = artifacts.get("raptor_manifests")
    if isinstance(manifests, dict):
        artifacts["raptor_manifests"] = {
            key: _resolve_under(paths.get("output_dir"), value)
            for key, value in manifests.items()
        }

    dataset_aliases = {
        "2wikimultihopqa": "twowikimultihopqa",
        "graphrag-bench-medical": "graphrag_bench_medical",
        "graphrag-bench-novel": "graphrag_bench_novel",
        "mab-lme": "mab_lme",
    }

    for path in config_root.rglob("*.yaml"):
        relative = path.relative_to(config_root).as_posix()
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, yaml.YAMLError):
            continue
        if not isinstance(payload, dict):
            continue
        _rebase_machine_paths(payload, paths)

        config_values = payload.get("config")
        if isinstance(config_values, dict) and devices.get("method") and "device" in config_values:
            config_values["device"] = devices["method"]
        if isinstance(config_values, dict) and relative.startswith("models/"):
            model_stem = path.stem.lower().replace("-", "_")
            checkpoint_method = next((name for name in (models.get("checkpoints", {}) or {})
                                      if name in model_stem), None)
            model_kind = (
                "embedding" if "embed" in path.stem.lower() else
                "reranker" if "rerank" in path.stem.lower() else "llm"
            )
            model_value = (method_models.get(checkpoint_method) if checkpoint_method else None)
            if not model_value:
                model_value = models.get(model_kind)
            if model_value:
                model_key = "model_name_or_path" if model_kind == "embedding" else "model"
                if model_key in config_values:
                    config_values[model_key] = model_value
            method_url = method_services.get(checkpoint_method) if checkpoint_method else None
            model_url = method_url or services.get("llm_base_url")
            if model_kind == "llm" and model_url:
                if "base_url" in config_values:
                    config_values["base_url"] = model_url
            if model_kind == "embedding" and devices.get("embedding"):
                config_values["device"] = devices["embedding"]
            if model_kind == "reranker" and devices.get("reranker"):
                config_values["device"] = devices["reranker"]

        if relative.startswith("datasets/"):
            key = path.stem
            override = datasets.get(key)
            if override is None:
                override = datasets.get(dataset_aliases.get(key, ""))
            if override is not None:
                _patch_dataset(payload, _resolve_dataset_paths(override, paths.get("data_root"),
                                                               in_dataset_map=True))

        # Global model/service/device fields apply only to the matching config
        # sections, preserving method protocol parameters.
        llm = payload.get("llm")
        if isinstance(llm, dict):
            if models.get("llm"):
                for key in ("model", "default_model", "hotpotqa_model", "rat_model"):
                    if key in llm:
                        llm[key] = models["llm"]
            if services.get("llm_base_url"):
                llm["base_url"] = services["llm_base_url"]

        method_name_hint = path.stem.lower().replace("-", "_")
        hinted_method = next((name for name in method_services
                              if name in method_name_hint), None)
        override_url = (method_services.get(hinted_method) if hinted_method
                        else services.get("llm_base_url"))
        for section_name in ("llm", "answer_llm", "memory_llm", "embedder",
                             "embedding", "reranker"):
            section = payload.get(section_name)
            if not isinstance(section, dict):
                continue
            inline = section.get("overrides")
            if not isinstance(inline, dict):
                continue
            if section_name in {"llm", "answer_llm", "memory_llm"}:
                model_value = (models.get("memory_llm") if section_name == "memory_llm"
                               else models.get("llm"))
                if model_value and "model" in inline:
                    inline["model"] = model_value
                if override_url and "base_url" in inline:
                    inline["base_url"] = override_url
            elif section_name in {"embedder", "embedding"}:
                if models.get("embedding"):
                    for key in ("model", "model_name_or_path"):
                        if key in inline:
                            inline[key] = models["embedding"]
                if devices.get("embedding") and "device" in inline:
                    inline["device"] = devices["embedding"]
            elif section_name == "reranker":
                if models.get("reranker"):
                    for key in ("model", "model_name_or_path"):
                        if key in inline:
                            inline[key] = models["reranker"]
                if devices.get("reranker") and "device" in inline:
                    inline["device"] = devices["reranker"]

        for section_name in ("embedding", "embedder"):
            section = payload.get(section_name)
            if isinstance(section, dict):
                if models.get("embedding"):
                    for key in ("model", "model_name_or_path"):
                        if key in section:
                            section[key] = models["embedding"]
                if devices.get("embedding") and "device" in section:
                    section["device"] = devices["embedding"]

        reranker = payload.get("reranker")
        if isinstance(reranker, dict):
            if models.get("reranker"):
                for key in ("model", "model_name_or_path"):
                    if key in reranker:
                        reranker[key] = models["reranker"]
            if devices.get("reranker") and "device" in reranker:
                reranker["device"] = devices["reranker"]

        retrieval = payload.get("retrieval")
        if isinstance(retrieval, dict):
            if devices.get("embedding") and "device" in retrieval:
                retrieval["device"] = devices["embedding"]
            if devices.get("reranker") and "reranker_device" in retrieval:
                retrieval["reranker_device"] = devices["reranker"]
        retriever = payload.get("retriever")
        if isinstance(retriever, dict) and devices.get("embedding"):
            retriever["device"] = devices["embedding"]
        if devices.get("method") and "device" in payload:
            payload["device"] = devices["method"]

        # Named method checkpoints are portable machine settings rather than
        # algorithm parameters. The config key is the method family name.
        method_name = path.stem
        checkpoints = models.get("checkpoints", {}) or {}
        config = payload.get("config")
        if isinstance(config, dict) and checkpoints.get(method_name):
            for key in ("checkpoint_path", "model_path", "model_name_or_path"):
                if key in config:
                    config[key] = checkpoints[method_name]
        if payload.get("checkpoint_path") and checkpoints.get(method_name):
            payload["checkpoint_path"] = checkpoints[method_name]

        method_repos = paths.get("method_repos", {}) or {}
        if isinstance(config, dict) and method_repos.get(method_name):
            for key in ("repo", "source_path", "repository"):
                if key in config:
                    config[key] = method_repos[method_name]
        if method_repos.get(method_name):
            _replace_key(payload, "repo", method_repos[method_name])
        for method_key, repo_path in method_repos.items():
            section = payload.get(method_key)
            if isinstance(section, dict) and "repo" in section:
                section["repo"] = repo_path

        if relative.startswith("experiments/") and path.stem == "instructrag_suite.example":
            if models.get("llm"):
                payload["model"] = models["llm"]
            if method_repos.get("instructrag"):
                payload["instructrag_repo"] = method_repos["instructrag"]
            if paths.get("instructrag_demos"):
                payload["demos"] = _resolve_under(paths.get("data_root"),
                                                   paths["instructrag_demos"])
            instructrag_data = datasets.get("instructrag", {}) or {}
            if isinstance(instructrag_data, dict):
                current = payload.setdefault("datasets", {})
                for key, value in instructrag_data.items():
                    if key in current and value is not None:
                        current[key] = _resolve_dataset_paths(
                            value, paths.get("data_root"), in_dataset_map=True
                        )

        if relative.startswith("experiments/") and paths.get("output_dir"):
            payload["output_dir"] = paths["output_dir"]

        # Arbitrary cache/workspace paths remain grouped under one machine
        # config and are applied by stable field name.
        path_overrides = {
            "tree_cache_dir": artifacts.get("raptor_cache_dir"),
            "numba_cache_dir": artifacts.get("raptor_numba_cache_dir"),
            "tiktoken_cache_dir": artifacts.get("raptor_tiktoken_cache_dir"),
            "hf_home": artifacts.get("hf_cache_dir"),
            "workspace_root": artifacts.get("graphrag_workspace_root"),
            "nltk_data": artifacts.get("nltk_data_dir"),
            "state_dir": artifacts.get("memory_state_dir"),
            "prompt_dir": paths.get("graphrag_prompt_dir"),
        }
        for key, value in path_overrides.items():
            if value is not None:
                _replace_key(payload, key, value)
        if artifacts.get("raptor_manifests") is not None:
            _replace_key(payload, "qa_tree_manifests", artifacts["raptor_manifests"])

        service_overrides = {
            "embedding_url": services.get("drag_embedding_url"),
            "drag_embedding_url": services.get("drag_embedding_url"),
            "letta_base_url": services.get("letta_base_url"),
            "memory_embedding_base_url": services.get("memory_embedding_base_url"),
            "memory_llm_base_url": services.get("memory_llm_base_url"),
        }
        for key, value in service_overrides.items():
            if value is not None:
                _replace_key(payload, key, value)
        if models.get("memory_llm"):
            _replace_key(payload, "memory_llm_model", models["memory_llm"])
        if models.get("llm"):
            for key in ("llm_model", "answer_llm_model"):
                _replace_key(payload, key, models["llm"])
        if models.get("embedding"):
            _replace_key(payload, "memory_embedding_model", models["embedding"])
        if models.get("reranker"):
            _replace_key(payload, "reranker_model", models["reranker"])
        if models.get("tokenizer"):
            for key in ("tokenizer_model", "answer_tokenizer_model", "ingest_tokenizer_model"):
                _replace_key(payload, key, models["tokenizer"])
        for config_name, overrides in (services.get("config_overrides", {}) or {}).items():
            if relative == config_name and isinstance(overrides, dict):
                _merge_dict(payload, overrides)

        # Rewrite references in every copied config so runners that resolve
        # refs from the repository root still use this machine-specific tree.
        _rewrite_refs(payload, config_root)

        # Explicit overrides provide an escape hatch for uncommon path-bearing
        # fields without forcing edits to the shared experiment YAMLs.
        for config_name, overrides in (machine.get("overrides", {}) or {}).items():
            if relative == config_name and isinstance(overrides, dict):
                _merge_dict(payload, overrides)

        path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _replace_key(value: Any, key: str, replacement: Any) -> None:
    if isinstance(value, dict):
        for current_key, child in value.items():
            if current_key == key:
                value[current_key] = replacement
            else:
                _replace_key(child, key, replacement)
    elif isinstance(value, list):
        for child in value:
            _replace_key(child, key, replacement)


def _rewrite_refs(value: Any, config_root: Path) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "ref" and isinstance(child, str) and child.startswith("configs/"):
                value[key] = str(config_root.parent / child)
            else:
                _rewrite_refs(child, config_root)
    elif isinstance(value, list):
        for child in value:
            _rewrite_refs(child, config_root)


def make_machine_config_tree(repo_root: Path, selected_config: Path,
                             machine_config: Path) -> tuple[tempfile.TemporaryDirectory, Path]:
    """Return a temporary config root and an overlaid copy of selected_config."""
    machine = yaml.safe_load(machine_config.read_text(encoding="utf-8")) or {}
    if not isinstance(machine, dict):
        raise ValueError(f"Machine config must contain a YAML mapping: {machine_config}")
    temporary = tempfile.TemporaryDirectory(prefix="ragbench-machine-config-")
    temp_root = Path(temporary.name)
    config_root = temp_root / "configs"
    shutil.copytree(repo_root / "configs", config_root)
    _patch_tree(config_root, machine)

    selected = selected_config.resolve()
    try:
        relative = selected.relative_to(repo_root / "configs")
        effective = config_root / relative
    except ValueError:
        effective = config_root / "experiments" / selected.name
        shutil.copy2(selected, effective)
        payload = yaml.safe_load(effective.read_text(encoding="utf-8")) or {}
        if isinstance(payload, dict):
            paths = machine.get("paths", {}) or {}
            models = machine.get("models", {}) or {}
            datasets = machine.get("datasets", {}) or {}
            if models.get("llm"):
                payload["model"] = models["llm"]
            if paths.get("method_repos", {}).get("instructrag"):
                payload["instructrag_repo"] = paths["method_repos"]["instructrag"]
            if paths.get("instructrag_demos"):
                payload["demos"] = paths["instructrag_demos"]
            if isinstance(datasets.get("instructrag"), dict):
                payload.setdefault("datasets", {}).update(datasets["instructrag"])
            if paths.get("output_dir"):
                payload["output_dir"] = paths["output_dir"]
            _rewrite_refs(payload, config_root)
            effective.write_text(
                yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
    return temporary, effective

