"""Apply local machine settings to experiment configs in memory."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


def _machine_config_path() -> Path | None:
    configured = os.environ.get("RAGBENCH_USER_CONFIG")
    if configured:
        return Path(configured).expanduser().resolve()
    default = Path(__file__).resolve().parents[2] / "configs" / "user.yaml"
    return default if default.is_file() else None


def load_machine_config(path: Path, repo_root: Path) -> dict[str, Any]:
    """Load local machine settings without generating or copying config files."""
    machine_path = _machine_config_path()
    if machine_path is None:
        return {}
    value = yaml.safe_load(machine_path.read_text(encoding="utf-8")) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Machine config must contain a YAML mapping: {machine_path}")
    artifacts = value.get("artifacts", {}) or {}
    tiktoken_cache = (artifacts.get("tiktoken_cache_dir") or
                      artifacts.get("raptor_tiktoken_cache_dir"))
    if tiktoken_cache and not os.environ.get("TIKTOKEN_CACHE_DIR"):
        cache_path = Path(tiktoken_cache).expanduser()
        if not cache_path.is_absolute():
            output_root = Path((value.get("paths", {}) or {}).get("output_dir") or "results").expanduser()
            if not output_root.is_absolute():
                output_root = repo_root / output_root
            cache_path = output_root / cache_path
        os.environ["TIKTOKEN_CACHE_DIR"] = str(cache_path.resolve())
    return value


def apply_machine_overrides(payload: dict[str, Any], path: Path,
                            repo_root: Path) -> dict[str, Any]:
    """Apply machine-only settings to one YAML mapping in memory."""
    machine = load_machine_config(path, repo_root)
    fresh_memory = os.environ.get("RAGBENCH_FRESH_MEMORY") == "1"
    if not machine and not fresh_memory:
        return payload
    payload = copy.deepcopy(payload)
    paths = machine.get("paths", {}) or {}
    models = machine.get("models", {}) or {}
    services = machine.get("services", {}) or {}
    devices = machine.get("devices", {}) or {}
    artifacts = machine.get("artifacts", {}) or {}
    relative = None
    try:
        relative = path.resolve().relative_to(repo_root.resolve() / "configs").as_posix()
    except ValueError:
        relative = path.name

    def replace_roots(value: Any) -> Any:
        replacements = (
            ("/raid5/zhiyangli/LLM-KnowledgeArena-Results", paths.get("output_dir")),
            ("/raid5/lhz/LLM-KnowledgeArena-Results", paths.get("output_dir")),
            ("/raid5/zhiyangli/benchmark", paths.get("data_root")),
            ("/raid5/zhiyangli/model", paths.get("model_root")),
            ("./results", paths.get("output_dir")), ("results", paths.get("output_dir")),
            ("./data/benchmark", paths.get("data_root")), ("data/benchmark", paths.get("data_root")),
            ("./models", paths.get("model_root")), ("models", paths.get("model_root")),
        )
        if isinstance(value, dict):
            return {key: replace_roots(child) for key, child in value.items()}
        if isinstance(value, list):
            return [replace_roots(child) for child in value]
        if isinstance(value, str):
            for prefix, root in replacements:
                if root and (value == prefix or value.startswith(prefix + "/")):
                    return str(Path(root).expanduser() / value[len(prefix):].lstrip("/"))
        return value

    payload = replace_roots(payload)
    stem = Path(relative).stem.lower().replace("-", "_")
    local_models = {
        key: _resolve_under(paths.get("model_root"), models.get(key))
        for key in ("embedding", "drag_embedding", "reranker", "tokenizer")
    }
    if relative.startswith("datasets/"):
        aliases = {"2wikimultihopqa": "twowikimultihopqa", "mab_lme": "mab_lme"}
        override = (machine.get("datasets", {}) or {}).get(stem)
        if override is None:
            override = (machine.get("datasets", {}) or {}).get(aliases.get(stem, ""))
        if override is not None:
            _set_existing_path_fields(payload, _resolve_dataset_paths(
                override, paths.get("data_root"), in_dataset_map=True
            ))
    if relative.startswith("experiments/") and paths.get("output_dir"):
        payload["output_dir"] = paths["output_dir"]
    if relative.startswith("experiments/") and fresh_memory:
        method_name = os.environ.get("RAGBENCH_FRESH_MEMORY_METHOD", "")
        benchmark = os.environ.get("RAGBENCH_FRESH_MEMORY_BENCHMARK", "")
        method_config = payload.setdefault("method", {})
        overrides = method_config.setdefault("overrides", {})
        if method_name.startswith("tcr"):
            overrides["memory_snapshot_mode"] = "off"
            overrides["memory_snapshot_dir"] = None
        elif method_name in {"rsr", "rsr_truncate"}:
            configured_state_root = artifacts.get("memory_state_dir") or paths.get("memory_state_dir")
            if configured_state_root:
                state_root = Path(configured_state_root).expanduser()
                if not state_root.is_absolute():
                    state_root = Path(paths.get("output_dir", repo_root / "results")).expanduser() / state_root
                state_dir = state_root / method_name / benchmark
            else:
                state_root = Path(paths.get("output_dir", repo_root / "results")).expanduser()
                state_dir = state_root / "memory_states" / method_name / benchmark
            overrides["state_mode"] = "build"
            overrides["state_dir"] = str(state_dir)
    if Path(relative).name == "instructrag_suite.example.yaml":
        if models.get("llm"):
            payload["model"] = models["llm"]
            if not local_models.get("tokenizer"):
                llm_path = Path(str(models["llm"])).expanduser()
                if llm_path.is_dir():
                    payload["tokenizer_model"] = str(llm_path)
                elif "qwen3" in str(models["llm"]).lower() and paths.get("model_root"):
                    cand = Path(str(paths["model_root"])).expanduser() / "Qwen3.5-27B"
                    if cand.is_dir():
                        payload["tokenizer_model"] = str(cand)
        repo = (paths.get("method_repos", {}) or {}).get("instructrag")
        if repo:
            payload["instructrag_repo"] = repo
        demos = paths.get("instructrag_demos")
        if demos:
            payload["demos"] = _resolve_under(paths.get("data_root"), demos)
        instructrag_data = (machine.get("datasets", {}) or {}).get("instructrag", {}) or {}
        if isinstance(instructrag_data, dict):
            current = payload.setdefault("datasets", {})
            for key, value in instructrag_data.items():
                if key in current and value is not None:
                    current[key] = _resolve_under(paths.get("data_root"), value)

    def set_recursive(value: Any, key: str, replacement: Any) -> None:
        _replace_key(value, key, replacement)

    # Machine-level model and service settings apply only to existing fields,
    # which keeps experiment-specific protocol parameters intact.
    if models.get("llm"):
        for key in ("llm_model", "answer_llm_model", "default_model", "hotpotqa_model", "rat_model"):
            set_recursive(payload, key, models["llm"])
        for section_name in ("llm", "answer_llm"):
            section = payload.get(section_name)
            if isinstance(section, dict):
                for key in ("model", "default_model", "hotpotqa_model", "rat_model"):
                    if key in section:
                        section[key] = models["llm"]
    effective_memory_llm = models.get("memory_llm") or models.get("llm")
    if effective_memory_llm:
        set_recursive(payload, "memory_llm_model", effective_memory_llm)
        for section_name in ("memory_llm",):
            section = payload.get(section_name)
            if isinstance(section, dict) and "model" in section:
                section["model"] = effective_memory_llm
    if local_models.get("embedding"):
        set_recursive(payload, "memory_embedding_model", local_models["embedding"])
        if devices.get("embedding") is not None:
            set_recursive(payload, "memory_embedding_device", devices["embedding"])
        for section_name in ("embedder", "embedding"):
            section = payload.get(section_name)
            if isinstance(section, dict):
                for key in ("model", "model_name_or_path"):
                    if key in section:
                        section[key] = local_models["embedding"]
        if relative.startswith("models/") and any(tag in stem for tag in ("embed", "minilm")):
            config = payload.get("config")
            if isinstance(config, dict) and "model_name_or_path" in config:
                config["model_name_or_path"] = local_models["embedding"]
    if local_models.get("drag_embedding"):
        drag = payload.get("drag")
        if isinstance(drag, dict) and "embedding_model" in drag:
            drag["embedding_model"] = local_models["drag_embedding"]
    if local_models.get("reranker"):
        set_recursive(payload, "reranker_model", local_models["reranker"])
        section = payload.get("reranker")
        if isinstance(section, dict):
            for key in ("model", "model_name_or_path"):
                if key in section:
                    section[key] = local_models["reranker"]
        if relative.startswith("models/") and "rerank" in stem:
            config = payload.get("config")
            if isinstance(config, dict):
                for key in ("model", "model_name_or_path"):
                    if key in config:
                        config[key] = local_models["reranker"]
    if local_models.get("tokenizer"):
        for key in ("tokenizer_model", "answer_tokenizer_model", "ingest_tokenizer_model"):
            set_recursive(payload, key, local_models["tokenizer"])
    checkpoint = (models.get("checkpoints", {}) or {}).get(stem)
    if checkpoint:
        resolved_checkpoint = _resolve_under(paths.get("model_root"), checkpoint)
        set_recursive(payload, "checkpoint_path", resolved_checkpoint)
        set_recursive(payload, "model_path", resolved_checkpoint)

    if relative.startswith("models/"):
        config = payload.get("config")
        if isinstance(config, dict):
            if "device" in config and devices.get("method") is not None:
                config["device"] = devices["method"]
            if "model_name_or_path" in config and "embed" in stem and local_models.get("embedding"):
                config["model_name_or_path"] = local_models["embedding"]
            elif "model" in config:
                policy = next((name for name in (models.get("methods", {}) or {})
                               if name in stem), None)
                if policy:
                    config["model"] = models["methods"][policy]
                elif models.get("llm") and stem != "memory_r2_vllm":
                    config["model"] = models["llm"]

    policy = next((name for name in (services.get("methods", {}) or {})
                   if name in stem), None)
    url_for_stem = (services.get("methods", {}) or {}).get(policy) if policy else None
    default_url = url_for_stem or (None if stem == "memory_r2_vllm" else services.get("llm_base_url"))
    effective_memory_url = services.get("memory_llm_base_url") or services.get("llm_base_url")
    if default_url:
        for section_name in ("llm", "answer_llm", "memory_llm"):
            section = payload.get(section_name)
            if isinstance(section, dict):
                if "base_url" in section:
                    section["base_url"] = (effective_memory_url or default_url
                                           if section_name == "memory_llm" else default_url)
                inline = section.get("overrides")
                if isinstance(inline, dict) and "base_url" in inline:
                    inline["base_url"] = (effective_memory_url or default_url
                                          if section_name == "memory_llm" else default_url)
        set_recursive(payload, "llm_base_url", default_url)
        if relative.startswith("models/"):
            config = payload.get("config")
            if isinstance(config, dict) and "base_url" in config:
                config["base_url"] = default_url
    service_keys = {
        "memory_llm_base_url": effective_memory_url,
        "memory_embedding_base_url": services.get("memory_embedding_base_url"),
        "embedding_base_url": services.get("graphrag_embedding_base_url"),
        "letta_base_url": services.get("letta_base_url"),
        "embedding_url": services.get("drag_embedding_url"),
        "drag_embedding_url": services.get("drag_embedding_url"),
    }
    for key, value in service_keys.items():
        if value:
            set_recursive(payload, key, value)

    tiktoken_cache = (artifacts.get("raptor_tiktoken_cache_dir") or
                      artifacts.get("tiktoken_cache_dir"))
    for key, value in (("tree_cache_dir", artifacts.get("raptor_cache_dir")),
                       ("numba_cache_dir", artifacts.get("raptor_numba_cache_dir")),
                       ("tiktoken_cache_dir", tiktoken_cache),
                       ("workspace_root", artifacts.get("graphrag_workspace_root")),
                       ("nltk_data", artifacts.get("nltk_data_dir")),
                       ("prompt_dir", paths.get("graphrag_prompt_dir"))):
        if value:
            set_recursive(payload, key, _resolve_under(paths.get("output_dir"), value)
                          if key != "prompt_dir" else value)
    raptor_config = payload.get("raptor")
    if isinstance(raptor_config, dict):
        for key, artifact_key, root in (
            ("numba_cache_dir", "raptor_numba_cache_dir", paths.get("output_dir")),
            ("hf_home", "hf_cache_dir", paths.get("model_root")),
        ):
            if artifacts.get(artifact_key):
                raptor_config[key] = _resolve_under(root, artifacts[artifact_key])
        if tiktoken_cache:
            raptor_config["tiktoken_cache_dir"] = _resolve_under(
                paths.get("output_dir"), tiktoken_cache
            )
    graphrag_config = payload.get("graphrag")
    if isinstance(graphrag_config, dict) and artifacts.get("nltk_data_dir"):
        graphrag_config["nltk_data"] = _resolve_under(
            paths.get("output_dir"), artifacts["nltk_data_dir"]
        )
    if artifacts.get("hf_cache_dir"):
        set_recursive(payload, "hf_home",
                      _resolve_under(paths.get("model_root"), artifacts["hf_cache_dir"]))
    manifests = artifacts.get("raptor_manifests")
    if isinstance(manifests, dict) and manifests:
        set_recursive(payload, "qa_tree_manifests", {
            key: _resolve_under(paths.get("output_dir"), value)
            for key, value in manifests.items()
        })
    method_repos = paths.get("method_repos", {}) or {}
    repo_method = next((name for name in method_repos if name in stem), None)
    if repo_method:
        for key in ("repo", "repository", "source_path"):
            set_recursive(payload, key, method_repos[repo_method])
    for method_name, repo_path in method_repos.items():
        section = payload.get(method_name)
        if isinstance(section, dict):
            for key in ("repo", "repository", "source_path"):
                if key in section:
                    section[key] = repo_path
    if relative.startswith("methods/") and isinstance(payload.get("config"), dict):
        method_cls = str(payload.get("class") or "")
        no_think = {"chat_template_kwargs": {"enable_thinking": False}}
        if "qwen3" in str(effective_memory_llm or "").lower() and any(
            method_cls.startswith(prefix)
            for prefix in (
                "methods.amem.", "methods.mem0.", "methods.mem0_g.", "methods.magma.",
                "methods.memorybank.", "methods.ssr.", "methods.memoryos.", "methods.tcr",
            )
        ):
            payload["config"].setdefault("memory_llm_extra_body", copy.deepcopy(no_think))
        if "qwen3" in str(models.get("llm") or "").lower() and (
            method_cls.startswith("methods.zep.") or payload.get("name") in {"zep", "zep_docqa"}
        ):
            payload["config"].setdefault("answer_extra_body", copy.deepcopy(no_think))
    if devices.get("method") is not None:
        set_recursive(payload, "device", devices["method"])
    if devices.get("embedding") is not None:
        for key in ("device", "embedding_device"):
            set_recursive(payload, key, devices["embedding"])
    reranker_dev = devices.get("reranker") if devices.get("reranker") is not None else devices.get("embedding")
    if reranker_dev is not None:
        for key in ("reranker_device",):
            set_recursive(payload, key, reranker_dev)
        reranker = payload.get("reranker")
        if isinstance(reranker, dict) and "device" in reranker:
            reranker["device"] = reranker_dev

    for config_name, overrides in (services.get("config_overrides", {}) or {}).items():
        if relative == config_name and isinstance(overrides, dict):
            _merge_dict(payload, overrides)
    for config_name, overrides in (machine.get("overrides", {}) or {}).items():
        if relative == config_name and isinstance(overrides, dict):
            _merge_dict(payload, overrides)
    return payload


def load_config_yaml(path: Path | str, repo_root: Path) -> dict[str, Any]:
    """Load one config and apply local settings in memory."""
    config_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping: {config_path}")
    return apply_machine_overrides(payload, config_path, repo_root)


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
