"""Configuration loader and project path utilities."""

import os
from pathlib import Path
from typing import Any

import yaml

# Project root is the parent directory of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

REQUIRED_SECTIONS = ("project", "model", "target_classes", "paths")


def configure_ultralytics_env() -> Path:
    """Point Ultralytics settings to a project-local directory before importing it."""
    cfg_dir = PROJECT_ROOT / ".ultralytics"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir))
    return cfg_dir


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the YAML configuration file.

    Args:
        config_path: Optional path to a YAML configuration file. Defaults to
            ``config/config.yaml`` inside the project root.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If required top-level sections are missing or invalid.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")

    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ValueError(f"Missing required config sections: {', '.join(missing)}")

    return config


def resolve_project_path(relative_or_abs_path: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(relative_or_abs_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def ensure_project_directories(config: dict[str, Any]) -> dict[str, Path]:
    """Ensure all configured project directories exist and return their Paths."""
    resolved: dict[str, Path] = {}
    for key, rel_path in config.get("paths", {}).items():
        directory = resolve_project_path(rel_path)
        directory.mkdir(parents=True, exist_ok=True)
        resolved[key] = directory
    return resolved
