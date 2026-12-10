"""Shared helper utilities (configuration loading and reproducibility helpers)."""

from pathlib import Path
from typing import Any
import yaml


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration from the given file path."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)
