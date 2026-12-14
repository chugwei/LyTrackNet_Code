"""YAML configuration with inheritance and dotted-key overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml


class Config(dict):
    """A ``dict`` that also exposes its keys as attributes: ``cfg.tracker.metric``."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as error:
            raise AttributeError(name) from error
        return Config(value) if isinstance(value, dict) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        """Look a value up by dotted key, e.g. ``cfg.get_path("tracker.gaussian.alpha", 0.3)``."""
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return Config(node) if isinstance(node, dict) else node


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into ``base`` and return a new dict."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_overrides(items: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Turn ``["a.b=1", "tracker.metric=iou"]`` into a nested dict."""
    override: Dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like a.b=value")
        key, raw = item.split("=", 1)
        parts = [part for part in key.strip().split(".") if part]
        if not parts:
            raise ValueError(f"override {item!r} has an empty key")
        node = override
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return override


def load_config(path, overrides: Optional[Iterable[str]] = None) -> Config:
    """Load a YAML file.

    A file may name a parent with an ``inherit:`` key (a path relative to the file);
    the parent is loaded first and the file is merged on top of it. ``overrides``
    (``a.b=value`` strings) are applied last.
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("inherit", None)
    base = load_config(path.parent / parent) if parent else {}
    return Config(deep_update(base, deep_update(data, parse_overrides(overrides))))
