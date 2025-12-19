"""Central configuration helpers.

We keep all path resolution rooted at the repository so scripts work regardless
of the current working directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def resolve_path(path: str | Path, *, base_dir: Path = PROJECT_ROOT) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return base_dir / p


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
