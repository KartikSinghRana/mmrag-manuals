"""YAML config loading. All tunables live in configs/*.yaml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from mmrag.common.env import repo_root


def configs_dir() -> Path:
    return repo_root() / "configs"


@lru_cache(maxsize=None)
def load(name: str) -> dict[str, Any]:
    """Load configs/<name>.yaml as a dict (cached)."""
    path = configs_dir() / f"{name}.yaml"
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def get(name: str, dotted: str, default: Any = None) -> Any:
    """Read a dotted key, e.g. get('retrieval', 'hybrid.rrf_k')."""
    node: Any = load(name)
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def path(rel: str | Path) -> Path:
    """Resolve a repo-relative path from a config value."""
    p = Path(rel)
    return p if p.is_absolute() else repo_root() / p
