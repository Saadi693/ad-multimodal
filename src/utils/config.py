"""Configuration loading and path resolution.

All paths in ``config.yaml`` are relative to the repository root so the same
config works on Windows (local preprocessing) and Kaggle (training) without
edits. :func:`load_config` resolves them to absolute :class:`pathlib.Path`
objects under ``cfg["paths_abs"]`` and leaves the original strings untouched.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``config.yaml`` and resolve every entry of ``paths`` to an absolute path.

    Args:
        config_path: Path to a YAML config. Defaults to ``<repo>/config.yaml``.

    Returns:
        The parsed config dict with an extra ``paths_abs`` mapping
        (``None`` values are preserved) and ``repo_root``.
    """
    config_path = Path(config_path) if config_path else REPO_ROOT / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    root = config_path.resolve().parent
    cfg["repo_root"] = root
    cfg["paths_abs"] = {
        key: (None if val is None else _resolve(root, val))
        for key, val in cfg.get("paths", {}).items()
    }
    return cfg


def _resolve(root: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


def set_global_seed(seed: int) -> None:
    """Seed Python and NumPy RNGs (torch is seeded separately in Stage 4)."""
    random.seed(seed)
    np.random.seed(seed)
