"""Load the YAML config so every script reads settings from one place.

Every setting whose name ends in `_path` or `_dir` is resolved from the project
root (the folder with pyproject.toml), so scripts and notebooks work from any
sub-folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path("configs/config.yaml")
PATH_SUFFIXES = ("_path", "_dir")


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

    # make every path absolute so it works from any folder
    for section in cfg.values():
        if not isinstance(section, dict):
            continue
        for key, value in section.items():
            if key.endswith(PATH_SUFFIXES) and not Path(value).is_absolute():
                section[key] = str(root / value)
    return cfg
