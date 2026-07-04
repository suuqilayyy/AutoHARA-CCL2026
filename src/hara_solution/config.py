"""Configuration loading with no mandatory third-party dependency."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Config:
    model: str = "Qwen/Qwen3.6-35B-A3B"
    max_workers: int = 4
    knn_k: int = 41
    llm_low_confidence_threshold: float = 0.78
    llm_every_record: bool = True
    llm_update_labels: bool = False
    request_timeout_sec: int = 180
    cache_path: str = "outputs/llm_cache.jsonl"


def _coerce_scalar(value: str) -> Any:
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("'\"")


def _simple_yaml(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    if not path.exists():
        return data
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = _coerce_scalar(value)
    return data


def load_env_file(path: str | Path = ".env.local") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: str | None = None) -> Config:
    load_env_file(".env.local")
    if path:
        load_env_file(Path(path).parent.parent / ".env.local")

    values: dict[str, Any] = {}
    if path:
        values.update(_simple_yaml(Path(path)))

    env_map = {
        "HARA_MODEL": ("model", str),
        "HARA_MAX_WORKERS": ("max_workers", int),
        "HARA_KNN_K": ("knn_k", int),
        "HARA_LOW_CONF_THRESHOLD": ("llm_low_confidence_threshold", float),
        "HARA_LLM_EVERY_RECORD": ("llm_every_record", lambda value: value.lower() in {"1", "true", "yes", "on"}),
        "HARA_LLM_UPDATE_LABELS": ("llm_update_labels", lambda value: value.lower() in {"1", "true", "yes", "on"}),
        "HARA_REQUEST_TIMEOUT": ("request_timeout_sec", int),
        "HARA_CACHE_PATH": ("cache_path", str),
    }
    for env_name, (field, caster) in env_map.items():
        if os.getenv(env_name):
            values[field] = caster(os.environ[env_name])

    return Config(**{**Config().__dict__, **values})
