"""Tiny YAML loader and project-root path resolver shared by all 3 models."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    p = project_path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Configuration not found: {p}")
    with p.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict) or not isinstance(config.get("method"), str):
        raise ValueError(f"Config must be a YAML dictionary with 'method': {p}")
    return config


def project_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p
