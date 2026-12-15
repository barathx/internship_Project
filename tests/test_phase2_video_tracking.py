"""Phase 2 tests for animal detection and ByteTrack tracking in videos."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from src.config_loader import PROJECT_ROOT
from src.video_tracker import (
    CSV_FIELDNAMES,
    AnimalVideoTracker,
    InvalidVideoError,
)

IMAGES_DIR = PROJECT_ROOT / "data" / "images"
VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"
ALLOWED_CLASSES = {"bird", "cat", "dog", "horse", "cow"}


@pytest.fixture(scope="module")
def tracker() -> AnimalVideoTracker:
    """Load the YOLO26n video tracker once for the Phase 2 test suite."""
    return AnimalVideoTracker()


def test_track_multiple_animals_mp4(tracker: AnimalVideoTracker, tmp_path: Path) -> None:
    """Test 1: MP4 video with multiple animals produces tracked video and valid CSV."""
    out_video = tmp_path / "multi_tracked.mp4"
    out_csv = tmp_path / "multi_tracks.csv"

    result = tracker.process_video(
        VIDEOS_DIR / "multi_animals_sample.mp4",
        output_video_path=out_video,
        output_csv_path=out_csv,
    )

    assert result.total_frames == 45
    assert result.processed_frames == 45
    assert result.source_fps == pytest.approx(15.0, rel=0.05)
    assert result.duration_sec == pytest.approx(3.0, rel=0.05)
    assert result.processing_fps > 0
    assert len(result.unique_track_ids) >= 2
    assert result.total_detection_rows > 0

    # Verify annotated video playback via OpenCV
    assert out_video.exists() and out_video.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_video))
    assert cap.isOpened()
    read_count = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        read_count += 1
    cap.release()
    assert read_count == 45

    # Verify CSV schema and contents
    assert out_csv.exists()
    with out_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_FIELDNAMES
        rows = list(reader)

    assert len(rows) == result.total_detection_rows
    for row in rows:
        assert int(row["frame_number"]) >= 1
        assert row["animal_class"] in ALLOWED_CLASSES
        assert int(row["track_id"]) >= 1
        assert 0.0 < float(row["confidence"]) <= 1.0
        assert int(row["x2"]) >= int(row["x1"])
        assert int(row["y2"]) >= int(row["y1"])


def test_track_avi_video_format(tracker: AnimalVideoTracker, tmp_path: Path) -> None:
    """Verify AVI video input/output works alongside MP4."""
    avi_in = tmp_path / "horses_sample.avi"
    horses = cv2.imread(str(IMAGES_DIR / "horses_sample.jpg"))
    assert horses is not None
    h, w = horses.shape[:2]

    writer = cv2.VideoWriter(str(avi_in), cv2.VideoWriter_fourcc(*"XVID"), 10.0, (w, h))
    for _ in range(12):
        writer.write(horses)
    writer.release()

    out_video = tmp_path / "horses_tracked.avi"
    out_csv = tmp_path / "horses_tracks.csv"
    result = tracker.process_video(
        avi_in,
        output_video_path=out_video,
        output_csv_path=out_csv,
    )

    assert result.processed_frames == 12
    assert len(result.unique_track_ids_by_class["horse"]) >= 1
    assert out_video.exists() and out_video.stat().st_size > 0

    cap = cv2.VideoCapture(str(out_video))
    assert cap.isOpened()
    ok, first_frame = cap.read()
    cap.release()
    assert ok and first_frame is not None


def test_track_video_without_target_animals(tracker: AnimalVideoTracker, tmp_path: Path) -> None:
    """Test 2: Video with zero target animals produces 0 track IDs and header-only CSV."""
    out_video = tmp_path / "no_animals_tracked.mp4"
    out_csv = tmp_path / "no_animals_tracks.csv"

    result = tracker.process_video(
        VIDEOS_DIR / "no_animals_sample.mp4",
        output_video_path=out_video,
        output_csv_path=out_csv,
    )

    assert result.processed_frames == 30
    assert result.unique_track_ids == []
    assert result.total_detection_rows == 0
    assert out_video.exists() and out_video.stat().st_size > 0

    with out_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_FIELDNAMES
        assert list(reader) == []


def test_invalid_video_inputs_raise_gracefully(tracker: AnimalVideoTracker, tmp_path: Path) -> None:
    """Test 3: Missing, directory, empty, unsupported, and corrupt videos fail cleanly."""
    with pytest.raises(InvalidVideoError, match="not found"):
        tracker.process_video(tmp_path / "missing.mp4")

    with pytest.raises(InvalidVideoError, match="not a file"):
        tracker.process_video(tmp_path)

    empty_vid = tmp_path / "empty.mp4"
    empty_vid.write_bytes(b"")
    with pytest.raises(InvalidVideoError, match="empty"):
        tracker.process_video(empty_vid)

    wrong_ext = tmp_path / "notes.txt"
    wrong_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(InvalidVideoError, match="Unsupported video format"):
        tracker.process_video(wrong_ext)

    corrupt_vid = tmp_path / "corrupt.mp4"
    corrupt_vid.write_bytes(b"not a real video stream")
    with pytest.raises(InvalidVideoError):
        tracker.process_video(corrupt_vid)


def test_cli_handles_invalid_video_gracefully(tmp_path: Path) -> None:
    """Verify CLI returns exit code 1 with an [ERROR] message on invalid video input."""
    missing = tmp_path / "missing.avi"
    proc = subprocess.run(
        [sys.executable, "-m", "src.video_tracker", str(missing)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "[ERROR]" in proc.stdout
    assert "Traceback" not in proc.stderr
