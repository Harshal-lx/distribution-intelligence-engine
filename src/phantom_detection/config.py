"""Configuration loading and cross-platform path helpers.

Every path is built with :mod:`pathlib` (no hardcoded separators, no shell
calls) and every text file is opened with ``encoding="utf-8"`` so the currency
symbol used in the dashboard survives Windows ``cp1252`` consoles.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

NS_PER_SECOND = 1_000_000_000
NS_PER_HOUR = 3_600 * NS_PER_SECOND
NS_PER_DAY = 24 * NS_PER_HOUR

PATH_KEYS = ("raw_dir", "processed_dir", "output_dir")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``config.yaml`` (explicit UTF-8) and validate its main section."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle) or {}
    if "phantom_detection" not in config:
        raise ValueError(f"{path} is missing the 'phantom_detection' section")
    for key in ("simulation_days", "train_days", "calibration_days", "test_days"):
        if key not in config["phantom_detection"]:
            raise ValueError(f"{path}: phantom_detection.{key} is required")
    return config


def build_paths(
    config: Mapping[str, Any], override: Mapping[str, str | Path] | None = None
) -> dict[str, Path]:
    """Resolve the three data directories to absolute :class:`Path` objects.

    The root project config historically names the outputs directory
    ``paths.outputs_dir`` while Module 2 uses the canonical
    ``paths.output_dir`` key internally. Accept either spelling so the module
    works with both the shared root config and standalone configs, while
    explicit overrides always win.
    """
    configured = dict(config.get("paths", {}) or {})
    if "output_dir" not in configured and "outputs_dir" in configured:
        configured["output_dir"] = configured["outputs_dir"]
    if override:
        override_map = {k: v for k, v in override.items() if k in (*PATH_KEYS, "outputs_dir")}
        if "output_dir" not in override_map and "outputs_dir" in override_map:
            override_map["output_dir"] = override_map["outputs_dir"]
        configured.update(
            {k: v for k, v in override_map.items() if k in PATH_KEYS}
        )
    paths: dict[str, Path] = {}
    for key in PATH_KEYS:
        if key not in configured:
            raise KeyError(f"config.paths.{key} is required")
        value = Path(str(configured[key]))
        paths[key] = value if value.is_absolute() else (PROJECT_ROOT / value)
        paths[key] = paths[key].resolve()
    return paths


def ensure_directory(path: Path) -> Path:
    """Create ``path`` (and parents) if needed and return it."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def row_dir(paths: Mapping[str, Path], key: str, filename: str) -> Path:
    """Build a file path inside a resolved data directory."""
    return Path(paths[key]) / filename


def setting(config: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    """Read a nested configuration value with a default."""
    node: Any = config
    for key in keys:
        if not isinstance(node, Mapping) or key not in node:
            return default
        node = node[key]
    return node


def timestamp_to_ns(value: Any) -> int:
    """Convert a timestamp-like value to integer nanoseconds since epoch."""
    return int(np.datetime64(pd.Timestamp(value), "ns").astype("int64"))


def ns_to_timestamp(value: int) -> pd.Timestamp:
    """Convert integer nanoseconds since epoch to a :class:`pandas.Timestamp`."""
    return pd.Timestamp(np.datetime64(int(value), "ns"))


def to_ns_array(values: Any) -> np.ndarray:
    """Convert a datetime-like sequence to a contiguous ``int64`` ns array."""
    series = pd.Series(pd.to_datetime(values))
    return np.ascontiguousarray(series.to_numpy()).astype("datetime64[ns]").view("int64")


def currency_symbol(config: Mapping[str, Any]) -> str:
    """Currency symbol used in UI and console output (default ``₹``)."""
    return str(setting(config, "display", "currency_symbol", default="₹"))


def ensure_utf8_stdout() -> None:
    """Force UTF-8 on stdout/stderr so ``₹`` never breaks a Windows console."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (ValueError, OSError):  # pragma: no cover - non-reconfigurable stream
            pass
