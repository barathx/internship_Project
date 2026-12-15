"""Phase 0 verification tests for configuration and pretrained model setup."""

from pathlib import Path

from src.config_loader import PROJECT_ROOT, load_config, resolve_project_path
from src.verify_setup import check_yolo26_support


def test_config_loads_required_sections() -> None:
    """Verify config.yaml loads cleanly and contains the 5 selected animal classes."""
    config = load_config()
    assert config["model"]["name"] == "yolo26n.pt"
    assert config["model"]["fallback_name"] == "yolo11n.pt"

    target_classes = config["target_classes"]
    assert len(target_classes) == 5
    assert target_classes == {
        "bird": 14,
        "cat": 15,
        "dog": 16,
        "horse": 17,
        "cow": 19,
    }


def test_project_directories_exist() -> None:
    """Verify all configured directories exist under the project root."""
    config = load_config()
    for rel_path in config["paths"].values():
        path = resolve_project_path(rel_path)
        assert path.exists() and path.is_dir(), f"Missing directory: {path}"


def test_yolo26_supported_and_weights_present() -> None:
    """Verify Ultralytics supports YOLO26 and weights file exists in models/."""
    assert check_yolo26_support() is True
    config = load_config()
    weights_path = resolve_project_path(config["model"]["weights_path"])
    assert weights_path.exists(), f"Pretrained weights missing: {weights_path}"
    assert weights_path.stat().st_size > 1_000_000


def test_project_root_is_valid() -> None:
    """Verify PROJECT_ROOT points to the repository root containing config/."""
    assert (Path(PROJECT_ROOT) / "config" / "config.yaml").exists()
