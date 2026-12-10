"""Small shared helpers (config loading, file helpers)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]   # repository root (this file is in src/)


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load the YAML config. Relative paths are resolved against the project folder."""
    path = Path(path) if path else PROJECT_DIR / "configs" / "config.yaml"
    if not path.is_absolute() and not path.exists():
        path = PROJECT_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {path} is empty or invalid")
    return cfg


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def odd(n: float, minimum: int = 1) -> int:
    """Round to the nearest odd integer >= minimum (kernel sizes must be odd)."""
    n = max(minimum, int(round(n)))
    return n if n % 2 == 1 else n + 1
