"""Phase 3 tests for configurable polygon zones and appearance counting."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from src.config_loader import PROJECT_ROOT
from src.video_tracker import TrackedDetection
from src.zone_counter import (
    EVENT_CSV_FIELDNAMES,
    AnimalZoneMonitor,
    InvalidZoneConfigError,
    ZoneCounter,
    ZoneDefinition,
    ZonesConfig,
    load_zones_config,
)

VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"


def _make_zones_config(
    *,
    min_entry_frames: int = 2,
    exit_grace_frames: int = 5,
    iou_suppression_threshold: float = 0.45,
) -> ZonesConfig:
    """Build a deterministic two-zone pixel configuration for unit tests."""
    zone_a = ZoneDefinition(
        zone_id="zone_a",
        name="Zone A",
        polygon=[(100.0, 100.0), (400.0, 100.0), (400.0, 400.0), (100.0, 400.0)],
        normalized=False,
        color_bgr=(255, 180, 0),
    )
    zone_b = ZoneDefinition(
        zone_id="zone_b",
        name="Zone B",
        polygon=[(500.0, 100.0), (800.0, 100.0), (800.0, 400.0), (500.0, 400.0)],
        normalized=False,
        color_bgr=(80, 200, 120),
    )
    return ZonesConfig(
        zones=[zone_a, zone_b],
        anchor="center",
        min_entry_frames=min_entry_frames,
        exit_grace_frames=exit_grace_frames,
        iou_suppression_threshold=iou_suppression_threshold,
    )


def _det(
    frame: int,
    track_id: int,
    animal_class: str,
    bbox: tuple[int, int, int, int],
    conf: float = 0.85,
) -> TrackedDetection:
    return TrackedDetection(
        frame_number=frame,
        timestamp=f"00:00:{frame:02d}.000",
        animal_class=animal_class,
        track_id=track_id,
        confidence=conf,
        bbox=bbox,
    )


def test_animal_entering_zone() -> None:
    """Test 1: Animal outside zone_a then entering triggers 1 entry event."""
    counter = ZoneCounter(_make_zones_config(), frame_width=900, frame_height=500)

    # Frame 1: outside zone_a (center=(50, 200))
    assert counter.update(1, "00:00:00.000", [_det(1, 1, "dog", (20, 150, 80, 250))]) == []
    # Frame 2 & 3: inside zone_a (center=(200, 200)) -> confirmed on frame 3
    assert counter.update(2, "00:00:00.100", [_det(2, 1, "dog", (150, 150, 250, 250))]) == []
    events = counter.update(3, "00:00:00.200", [_det(3, 1, "dog", (155, 150, 255, 250))])

    assert len(events) == 1
    assert events[0].zone_id == "zone_a"
    assert events[0].animal_class == "dog"
    assert events[0].track_id == 1
    assert events[0].frame_number == 2
    assert counter.counts_by_zone["zone_a"] == 1


def test_animal_remaining_inside_zone_counted_once() -> None:
    """Test 2: Animal remaining inside a zone for 20 frames is counted only once."""
    counter = ZoneCounter(_make_zones_config(), frame_width=900, frame_height=500)

    for frame in range(1, 21):
        counter.update(frame, f"00:00:{frame:02d}.000", [_det(frame, 1, "cat", (150, 150, 250, 250))])

    assert len(counter.events) == 1
    assert counter.counts_by_zone["zone_a"] == 1
    assert counter.counts_by_class["cat"] == 1


def test_animal_leaving_and_reentering_zone() -> None:
    """Test 3: Animal leaving beyond exit_grace_frames and re-entering triggers 2 events."""
    counter = ZoneCounter(_make_zones_config(exit_grace_frames=4), frame_width=900, frame_height=500)

    # Enter and stay inside zone_a (frames 1-3)
    for f in range(1, 4):
        counter.update(f, f"00:00:0{f}.000", [_det(f, 1, "horse", (150, 150, 250, 250))])
    assert counter.counts_by_zone["zone_a"] == 1

    # Leave zone_a (frames 4-8 -> 5 frames absent >= exit_grace_frames=4)
    for f in range(4, 9):
        counter.update(f, f"00:00:0{f}.000", [_det(f, 1, "horse", (10, 150, 70, 250))])

    # Re-enter zone_a (frames 9-11)
    for f in range(9, 12):
        counter.update(f, f"00:00:{f:02d}.000", [_det(f, 1, "horse", (160, 150, 260, 250))])

    assert counter.counts_by_zone["zone_a"] == 2
    assert len(counter.events) == 2


def test_multiple_animals_entering_same_zone() -> None:
    """Test 4: Multiple distinct animals entering the same zone count separately."""
    counter = ZoneCounter(_make_zones_config(), frame_width=900, frame_height=500)

    for f in range(1, 4):
        dets = [
            _det(f, 1, "dog", (120, 120, 200, 220)),
            _det(f, 2, "cat", (280, 240, 360, 340)),
        ]
        counter.update(f, f"00:00:0{f}.000", dets)

    assert counter.counts_by_zone["zone_a"] == 2
    assert counter.counts_by_class["dog"] == 1
    assert counter.counts_by_class["cat"] == 1


def test_multiple_monitoring_zones() -> None:
    """Test 5: Animal visiting zone_a and then zone_b increments both zone counts."""
    counter = ZoneCounter(_make_zones_config(exit_grace_frames=3), frame_width=900, frame_height=500)

    for f in range(1, 4):
        counter.update(f, f"00:00:0{f}.000", [_det(f, 7, "cow", (150, 150, 250, 250))])
    for f in range(4, 7):
        counter.update(f, f"00:00:0{f}.000", [_det(f, 7, "cow", (550, 150, 650, 250))])

    assert counter.counts_by_zone["zone_a"] == 1
    assert counter.counts_by_zone["zone_b"] == 1
    assert len(counter.events) == 2


def test_tracking_interruption_avoids_duplicate_events() -> None:
    """Brief missing detections and overlapping ID-switch boxes do not double-count."""
    counter = ZoneCounter(_make_zones_config(exit_grace_frames=5), frame_width=900, frame_height=500)

    # Track ID 1 enters zone_a
    for f in (1, 2):
        counter.update(f, f"00:00:0{f}.000", [_det(f, 1, "dog", (150, 150, 250, 250))])
    assert counter.counts_by_zone["zone_a"] == 1

    # Brief 2-frame detection dropout (< exit_grace_frames=5)
    counter.update(3, "00:00:03.000", [])
    counter.update(4, "00:00:04.000", [])

    # Track ID switches to 9 at nearly the exact same bbox (high IoU)
    for f in (5, 6):
        counter.update(f, f"00:00:0{f}.000", [_det(f, 9, "dog", (152, 152, 252, 252))])

    # Same-frame duplicate class-flicker box overlaps Track ID 9
    for f in (7, 8):
        counter.update(
            f,
            f"00:00:0{f}.000",
            [
                _det(f, 9, "dog", (152, 152, 252, 252)),
                _det(f, 12, "cat", (154, 153, 250, 251)),
            ],
        )

    assert counter.counts_by_zone["zone_a"] == 1
    assert len(counter.events) == 1


@pytest.fixture(scope="module")
def monitor(tmp_path_factory: pytest.TempPathFactory) -> AnimalZoneMonitor:
    """Shared Phase 3 video zone monitor using an isolated test SQLite DB."""
    test_db = tmp_path_factory.mktemp("phase3_db") / "phase3_test.db"
    return AnimalZoneMonitor(db_path=test_db)


def test_no_animals_detected_video(monitor: AnimalZoneMonitor, tmp_path: Path) -> None:
    """Test 6: Video with zero animals produces 0 appearances and header-only event CSV."""
    out_vid = tmp_path / "no_animals_counted.mp4"
    out_csv = tmp_path / "no_animals_events.csv"
    result = monitor.process_video(
        VIDEOS_DIR / "no_animals_sample.mp4",
        output_video_path=out_vid,
        output_csv_path=out_csv,
    )

    assert result.total_appearances == 0
    assert all(c == 0 for c in result.counts_by_zone.values())
    assert out_vid.exists() and out_vid.stat().st_size > 0

    with out_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == EVENT_CSV_FIELDNAMES
        assert list(reader) == []


def test_real_multi_animal_video_zone_counting(monitor: AnimalZoneMonitor, tmp_path: Path) -> None:
    """End-to-end Phase 3 run on multi_animals_sample.mp4 with two configured zones."""
    out_vid = tmp_path / "multi_counted.mp4"
    out_csv = tmp_path / "multi_events.csv"
    result = monitor.process_video(
        VIDEOS_DIR / "multi_animals_sample.mp4",
        output_video_path=out_vid,
        output_csv_path=out_csv,
    )

    assert result.processed_frames == 45
    assert result.counts_by_zone["zone_left"] == 1
    assert result.counts_by_zone["zone_right"] == 2
    assert result.total_appearances == 3

    cap = cv2.VideoCapture(str(out_vid))
    assert cap.isOpened()
    ok, first = cap.read()
    cap.release()
    assert ok and first is not None

    with out_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == EVENT_CSV_FIELDNAMES
        rows = list(reader)
    assert len(rows) == 3


def test_invalid_zone_configurations(tmp_path: Path) -> None:
    """Test 7: Invalid zone JSON files raise InvalidZoneConfigError cleanly."""
    with pytest.raises(InvalidZoneConfigError, match="not found"):
        load_zones_config(tmp_path / "missing_zones.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(InvalidZoneConfigError, match="Invalid JSON"):
        load_zones_config(bad_json)

    # Fewer than 3 polygon vertices
    too_few_pts = tmp_path / "two_pts.json"
    too_few_pts.write_text(
        json.dumps(
            {
                "zones": [
                    {
                        "zone_id": "z1",
                        "name": "Bad Zone",
                        "normalized": True,
                        "polygon": [[0.1, 0.1], [0.5, 0.5]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(InvalidZoneConfigError, match="at least 3"):
        load_zones_config(too_few_pts)

    # Duplicate zone_id
    dup_ids = tmp_path / "dup.json"
    dup_ids.write_text(
        json.dumps(
            {
                "zones": [
                    {"zone_id": "z1", "name": "Z1", "normalized": True, "polygon": [[0, 0], [0.5, 0], [0.5, 0.5]]},
                    {"zone_id": "z1", "name": "Z2", "normalized": True, "polygon": [[0.5, 0.5], [1, 0.5], [1, 1]]},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(InvalidZoneConfigError, match="Duplicate zone_id"):
        load_zones_config(dup_ids)

    # Zero-area collinear polygon
    collinear = tmp_path / "collinear.json"
    collinear.write_text(
        json.dumps(
            {
                "zones": [
                    {"zone_id": "z1", "name": "Line", "normalized": True, "polygon": [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]]}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(InvalidZoneConfigError, match="zero area"):
        load_zones_config(collinear)


def test_cli_handles_invalid_zones_gracefully(tmp_path: Path) -> None:
    """Verify CLI reports [ERROR] and exits with code 1 when zones config is invalid."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.zone_counter",
            str(VIDEOS_DIR / "multi_animals_sample.mp4"),
            "--zones",
            str(tmp_path / "missing_zones.json"),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "[ERROR]" in proc.stdout
    assert "Traceback" not in proc.stderr
