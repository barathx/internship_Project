"""Phase 0 verification script: environment, dependencies, and YOLO26n model check."""

from __future__ import annotations

import importlib
import platform
import shutil
import sqlite3
import sys
from pathlib import Path

from src.config_loader import (
    PROJECT_ROOT,
    configure_ultralytics_env,
    ensure_project_directories,
    load_config,
    resolve_project_path,
)

# Set project-local Ultralytics config directory before importing ultralytics
configure_ultralytics_env()


def check_packages() -> dict[str, str]:
    """Import core packages and collect their installed versions."""
    package_modules = {
        "ultralytics": "ultralytics",
        "torch": "torch",
        "torchvision": "torchvision",
        "opencv-python": "cv2",
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "streamlit": "streamlit",
        "plotly": "plotly",
        "pyyaml": "yaml",
        "lap": "lap",
    }

    versions: dict[str, str] = {"sqlite3 (stdlib)": sqlite3.sqlite_version}
    for display_name, module_name in package_modules.items():
        module = importlib.import_module(module_name)
        versions[display_name] = getattr(module, "__version__", "installed (version unknown)")
    return versions


def check_yolo26_support() -> bool:
    """Check whether the installed Ultralytics package ships YOLO26 configs."""
    import ultralytics

    pkg_dir = Path(ultralytics.__file__).resolve().parent
    yolo26_cfg = pkg_dir / "cfg" / "models" / "26" / "yolo26.yaml"
    return yolo26_cfg.exists()


def select_device(configured_device: str) -> str:
    """Resolve 'auto' to 'cuda:0' when a CUDA GPU is available, else 'cpu'."""
    import torch

    if configured_device != "auto":
        return configured_device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def download_and_verify_model(weights_path: Path, model_name: str, device: str, target_classes: dict[str, int]) -> None:
    """Download pretrained weights if needed, load the model, and verify sanity."""
    import numpy as np
    from ultralytics import YOLO

    weights_path.parent.mkdir(parents=True, exist_ok=True)

    # Download via Ultralytics if weights are not yet saved in models/
    if not weights_path.exists():
        print(f"[INFO] Downloading pretrained model '{model_name}'...")
        temp_model = YOLO(model_name)
        downloaded_file = Path(model_name)
        if downloaded_file.exists() and downloaded_file.resolve() != weights_path.resolve():
            shutil.move(str(downloaded_file), str(weights_path))
        elif getattr(temp_model, "ckpt_path", None):
            ckpt = Path(temp_model.ckpt_path)
            if ckpt.exists() and ckpt.resolve() != weights_path.resolve():
                shutil.copy2(str(ckpt), str(weights_path))

    if not weights_path.exists():
        raise FileNotFoundError(f"Expected model weights at {weights_path}, but file was not created.")

    print(f"[INFO] Loading model from: {weights_path}")
    model = YOLO(str(weights_path))

    # Verify target animal classes exist in the model's label map
    names = model.names
    for class_name, expected_id in target_classes.items():
        actual_name = names.get(expected_id)
        if actual_name != class_name:
            raise ValueError(
                f"Class mismatch for ID {expected_id}: expected '{class_name}', got '{actual_name}'."
            )

    # Run a lightweight dummy-array forward pass to verify runtime execution
    dummy_frame = np.zeros((320, 320, 3), dtype=np.uint8)
    results = model.predict(source=dummy_frame, device=device, imgsz=320, verbose=False)
    if not results:
        raise RuntimeError("Model sanity forward pass returned no result objects.")

    size_mb = weights_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Model loaded successfully: {weights_path.name} ({size_mb:.2f} MB)")
    print(f"[OK] Task: {model.task} | Total classes: {len(names)} | Device: {device}")
    print(f"[OK] Verified target animal classes: {target_classes}")
    print("[OK] Dummy forward pass completed without errors.")


def main() -> int:
    """Run all Phase 0 environment and model checks."""
    print("=" * 64)
    print("PHASE 0: ENVIRONMENT & MODEL VERIFICATION")
    print("=" * 64)

    print(f"OS:           {platform.platform()}")
    print(f"Python:       {sys.version.split()[0]} ({sys.executable})")
    print(f"Project Root: {PROJECT_ROOT}")

    config = load_config()
    ensure_project_directories(config)
    print("[OK] Configuration loaded and project directories verified.")

    versions = check_packages()
    print("\nInstalled Package Versions:")
    for pkg, ver in versions.items():
        print(f"  - {pkg:<18} {ver}")

    import torch

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "None (CPU mode)"
    print(f"\nCUDA Available: {cuda_available} | GPU: {gpu_name}")

    yolo26_supported = check_yolo26_support()
    model_cfg = config["model"]
    selected_model = model_cfg["name"] if yolo26_supported else model_cfg["fallback_name"]
    weights_path = (
        resolve_project_path(model_cfg["weights_path"])
        if yolo26_supported
        else resolve_project_path("models") / model_cfg["fallback_name"]
    )
    print(f"YOLO26 Support: {yolo26_supported} -> Selected model: {selected_model}")

    device = select_device(model_cfg.get("device", "auto"))
    download_and_verify_model(
        weights_path=weights_path,
        model_name=selected_model,
        device=device,
        target_classes=config["target_classes"],
    )

    print("\n[SUCCESS] Phase 0 verification passed! Environment is ready for Phase 1.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
