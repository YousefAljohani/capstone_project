"""Load the YAML config so every script reads settings from one place.

Relative paths in the config are resolved from the project root (the folder
with pyproject.toml), so scripts and notebooks work from any sub-folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path("configs/config.yaml")


def find_project_root(start: str | Path | None = None) -> Path:
    """Walk up from the current folder until we find pyproject.toml."""
    start = Path(start or Path.cwd()).resolve()
    for folder in (start, *start.parents):
        if (folder / "pyproject.toml").exists():
            return folder
    return start


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    root = find_project_root()
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = root / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # make every dataset path absolute so it works from any folder
    for section in cfg.values():
        if isinstance(section, dict) and "raw_path" in section:
            raw_path = Path(section["raw_path"])
            if not raw_path.is_absolute():
                section["raw_path"] = str(root / raw_path)
    return cfg
