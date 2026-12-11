"""Configuration loading.

All settings live in ``configs/default.yaml``. Scripts accept ``--config`` to
point at another file and ``--set key.sub=value`` to override single values,
e.g. ``--set train.epochs=3 --set data.max_per_subject=200``.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

# Repository root = two levels above this file's package folder (src/drowsiness/..)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def _parse_value(raw: str) -> Any:
    """Turn a CLI string into int/float/bool/None/list using YAML rules."""
    return yaml.safe_load(raw)


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    """Apply ``a.b.c=value`` style overrides to a nested dict (returns a copy)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(raw)
    return cfg


def load_config(path: str | Path | None = None, overrides: Iterable[str] | None = None) -> dict:
    """Load YAML config, apply overrides and resolve relative paths to the repo root."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = apply_overrides(cfg, overrides)
    return cfg


def resolve(path: str | Path) -> Path:
    """Resolve a path from the config relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def add_config_args(parser) -> None:
    """Add the shared --config / --set arguments to an argparse parser."""
    parser.add_argument("--config", default=None, help="Path to YAML config (default: configs/default.yaml)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="Override a config value, e.g. --set train.epochs=5 (repeatable)")
