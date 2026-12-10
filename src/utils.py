"""Shared helper utilities (configuration loading, mode resolution, and cache hashing)."""

import hashlib
import json
from pathlib import Path
from typing import Any
import yaml


VALID_DATASET_MODES = ("development", "reduced", "full")


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration from the given file path."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_dataset_mode_streams(
    config: dict[str, Any],
    mode: str | None = None,
    num_streams_override: int | None = None,
) -> tuple[str, int]:
    """Resolve the active dataset mode ('development', 'reduced', 'full') and stream count."""
    ds_cfg = config["dataset"]
    if num_streams_override is not None:
        if num_streams_override <= 0:
            raise ValueError("num_streams_override must be positive.")
        modes_map = ds_cfg.get("modes", {"development": 10, "reduced": 40, "full": 100})
        matched_mode = next(
            (name for name, count in modes_map.items() if int(count) == int(num_streams_override)),
            "custom",
        )
        return matched_mode, int(num_streams_override)

    selected_mode = (mode if mode is not None else ds_cfg.get("mode", "full")).lower()
    modes_map = ds_cfg.get("modes", {"development": 10, "reduced": 40, "full": 100})
    if selected_mode not in modes_map:
        raise ValueError(
            f"Unknown dataset mode {selected_mode!r}; expected one of {tuple(modes_map.keys())}."
        )
    return selected_mode, int(modes_map[selected_mode])


def compute_config_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for cache-key verification."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json_if_exists(path: str | Path) -> dict[str, Any] | None:
    """Read a JSON file if it exists and is valid JSON; otherwise return None."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        with p.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a JSON payload cleanly, creating parent directories if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
