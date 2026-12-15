"""Phase 1 tests for animal detection in images."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from src.config_loader import PROJECT_ROOT
from src.image_detector import AnimalImageDetector, InvalidImageError

IMAGES_DIR = PROJECT_ROOT / "data" / "images"
ALLOWED_CLASSES = {"bird", "cat", "dog", "horse", "cow"}


@pytest.fixture(scope="module")
def detector() -> AnimalImageDetector:
    """Load the YOLO26n image detector once for the Phase 1 test suite."""
    return AnimalImageDetector()


def test_detect_single_animal_image(detector: AnimalImageDetector, tmp_path: Path) -> None:
    """Test 1: Image containing a dog (plus non-target objects like bicycle/truck)."""
    output_file = tmp_path / "dog_out.jpg"
    result = detector.detect(IMAGES_DIR / "dog_sample.jpg", output_path=output_file)

    assert result.total_count >= 1
    assert result.class_counts["dog"] >= 1
    assert sum(result.class_counts.values()) == result.total_count
    assert set(result.class_counts.keys()) == ALLOWED_CLASSES
    assert all(det.class_name in ALLOWED_CLASSES for det in result.detections)
    assert all(0.0 < det.confidence <= 1.0 for det in result.detections)

    assert output_file.exists()
    saved_img = cv2.imread(str(output_file))
    assert saved_img is not None and saved_img.shape[0] > result.image_height


def test_detect_multiple_animal_classes(detector: AnimalImageDetector, tmp_path: Path) -> None:
    """Test 2: Image containing multiple target animal classes (cat and bird)."""
    output_file = tmp_path / "cat_bird_out.jpg"
    result = detector.detect(IMAGES_DIR / "cat_bird_sample.jpg", output_path=output_file)

    detected_classes = {det.class_name for det in result.detections}
    assert len(detected_classes) >= 2
    assert "cat" in detected_classes
    assert "bird" in detected_classes
    assert result.class_counts["cat"] >= 1
    assert result.class_counts["bird"] >= 1
    assert result.total_count == sum(result.class_counts.values())
    assert output_file.exists()


def test_detect_image_without_target_animals(detector: AnimalImageDetector, tmp_path: Path) -> None:
    """Test 3: Image containing buses/people but zero target animals."""
    output_file = tmp_path / "no_animals_out.jpg"
    result = detector.detect(IMAGES_DIR / "no_animals.jpg", output_path=output_file)

    assert result.total_count == 0
    assert result.detections == []
    assert all(count == 0 for count in result.class_counts.values())
    assert output_file.exists()
    saved_img = cv2.imread(str(output_file))
    assert saved_img is not None


def test_invalid_image_inputs_raise_gracefully(detector: AnimalImageDetector, tmp_path: Path) -> None:
    """Test 4: Missing, directory, empty, and corrupt files raise InvalidImageError."""
    # 1. Missing file
    with pytest.raises(InvalidImageError, match="not found"):
        detector.detect(tmp_path / "does_not_exist.jpg")

    # 2. Directory instead of file
    with pytest.raises(InvalidImageError, match="not a file"):
        detector.detect(tmp_path)

    # 3. Empty 0-byte file
    empty_file = tmp_path / "empty.jpg"
    empty_file.write_bytes(b"")
    with pytest.raises(InvalidImageError, match="empty"):
        detector.detect(empty_file)

    # 4. Corrupt non-image bytes with .jpg extension
    corrupt_file = tmp_path / "corrupt.jpg"
    corrupt_file.write_text("not an image file", encoding="utf-8")
    with pytest.raises(InvalidImageError, match="Could not decode"):
        detector.detect(corrupt_file)


def test_cli_handles_invalid_image_gracefully(tmp_path: Path) -> None:
    """Verify the CLI exits cleanly with code 1 and an [ERROR] message on invalid input."""
    missing = tmp_path / "missing.jpg"
    proc = subprocess.run(
        [sys.executable, "-m", "src.image_detector", str(missing)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "[ERROR]" in proc.stdout
    assert "Traceback" not in proc.stderr
