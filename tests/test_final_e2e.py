"""Phase D (Final Comprehensive Testing): 16-scenario End-to-End system tests."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app.ui.components import prepare_review_table
from src.analytics import AnimalActivityAnalytics
from src.config_loader import PROJECT_ROOT
from src.database import AnimalMonitoringDB
from src.image_detector import AnimalImageDetector, InvalidImageError
from src.video_tracker import AnimalVideoTracker, InvalidVideoError
from src.zone_counter import AnimalZoneMonitor, ZoneDefinition

IMAGES_DIR = PROJECT_ROOT / "data" / "images"
VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"
EVAL_VIDEOS_DIR = PROJECT_ROOT / "data" / "evaluation" / "videos"
EVAL_REENTRY_ZONES = PROJECT_ROOT / "data" / "evaluation" / "eval_zones_reentry.json"


@pytest.fixture(scope="module")
def e2e_detector() -> AnimalImageDetector:
    return AnimalImageDetector()


@pytest.fixture(scope="module")
def e2e_tracker() -> AnimalVideoTracker:
    return AnimalVideoTracker()


def test_e2e_scenarios_1_to_4_images(
    e2e_detector: AnimalImageDetector, tmp_path: Path
) -> None:
    """Scenarios 1-4: Single-animal, multi-animal, negative, and corrupted images."""
    # 1. Single-animal image
    r1 = e2e_detector.detect(IMAGES_DIR / "dog_sample.jpg", output_path=tmp_path / "s1.jpg")
    assert r1.total_count == 1 and r1.class_counts["dog"] == 1
    assert (tmp_path / "s1.jpg").exists()

    # 2. Multiple-animal image
    r2 = e2e_detector.detect(IMAGES_DIR / "horses_sample.jpg", output_path=tmp_path / "s2.jpg")
    assert r2.total_count >= 4 and r2.class_counts["horse"] >= 4
    assert (tmp_path / "s2.jpg").exists()

    # 3. Negative image
    r3 = e2e_detector.detect(IMAGES_DIR / "no_animals.jpg", output_path=tmp_path / "s3.jpg")
    assert r3.total_count == 0 and r3.detections == []
    assert (tmp_path / "s3.jpg").exists()

    # 4. Corrupted image
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"\xff\xd8\xff\xe0CORRUPT_DATA_NOT_JPEG")
    with pytest.raises(InvalidImageError):
        e2e_detector.detect(corrupt)


def test_e2e_scenarios_5_to_8_videos(
    e2e_tracker: AnimalVideoTracker, tmp_path: Path
) -> None:
    """Scenarios 5-8: Single-animal, multi-animal, empty, and corrupted videos."""
    # 5. Single-animal video (cat_laser_reentry)
    r5 = e2e_tracker.process_video(
        EVAL_VIDEOS_DIR / "cat_laser_reentry.mp4",
        output_video_path=tmp_path / "s5.mp4",
        output_csv_path=tmp_path / "s5.csv",
        max_frames=30,
    )
    assert r5.processed_frames == 30
    assert len(r5.unique_track_ids) >= 1
    assert "cat" in r5.unique_track_ids_by_class

    # 6. Multiple-animal video (multi_animals_sample)
    r6 = e2e_tracker.process_video(
        VIDEOS_DIR / "multi_animals_sample.mp4",
        output_video_path=tmp_path / "s6.mp4",
        output_csv_path=tmp_path / "s6.csv",
    )
    assert r6.processed_frames == 45
    assert len(r6.unique_track_ids) >= 3

    # 7. Empty video (0-byte file)
    empty_v = tmp_path / "empty.mp4"
    empty_v.write_bytes(b"")
    with pytest.raises(InvalidVideoError, match="empty"):
        e2e_tracker.process_video(empty_v)

    # 8. Corrupted video
    corrupt_v = tmp_path / "corrupt.mp4"
    corrupt_v.write_text("not a valid mp4 stream", encoding="utf-8")
    with pytest.raises(InvalidVideoError):
        e2e_tracker.process_video(corrupt_v)


def test_e2e_scenarios_9_to_12_zones_and_multi_session_db(
    e2e_tracker: AnimalVideoTracker, tmp_path: Path
) -> None:
    """Scenarios 9-12: Zone entry, exit/re-entry, crossing animals, and multi-session SQLite."""
    db_file = tmp_path / "e2e_multi.db"

    # 9. Zone entry (multi_animals_sample -> 3 entries saved to session 1)
    m9 = AnimalZoneMonitor(db_path=db_file, save_to_db=True)
    m9.video_tracker = e2e_tracker
    r9 = m9.process_video(
        VIDEOS_DIR / "multi_animals_sample.mp4",
        output_video_path=tmp_path / "s9_counted.mp4",
        output_csv_path=tmp_path / "s9_events.csv",
    )
    assert r9.total_appearances == 3
    assert r9.session_id == 1

    # 10. Zone exit and re-entry clip (cat_laser_reentry -> session 2)
    m10 = AnimalZoneMonitor(zones_path=EVAL_REENTRY_ZONES, db_path=db_file, save_to_db=True)
    m10.video_tracker = e2e_tracker
    r10 = m10.process_video(
        EVAL_VIDEOS_DIR / "cat_laser_reentry.mp4",
        output_video_path=tmp_path / "s10_counted.mp4",
        output_csv_path=tmp_path / "s10_events.csv",
    )
    assert r10.total_appearances >= 1
    assert r10.session_id == 2
    assert (tmp_path / "s10_counted.mp4").exists()

    # 11. Multiple animals crossing (two_cats_crossing -> session 3)
    m11 = AnimalZoneMonitor(db_path=db_file, save_to_db=True)
    m11.video_tracker = e2e_tracker
    r11 = m11.process_video(
        EVAL_VIDEOS_DIR / "two_cats_crossing.mp4",
        output_video_path=tmp_path / "s11_counted.mp4",
        output_csv_path=tmp_path / "s11_events.csv",
        max_frames=60,
    )
    assert r11.processed_frames == 60
    assert r11.session_id == 3

    # 12. Multiple sessions persisted and queryable together
    db = AnimalMonitoringDB(db_path=db_file)
    sessions_df = db.get_sessions()
    assert len(sessions_df) == 3
    ana = AnimalActivityAnalytics(db_path=db_file)
    rep = ana.generate_summary_report()
    assert rep["total_appearances"] == r9.total_appearances + r10.total_appearances + r11.total_appearances


def test_e2e_scenarios_13_to_16_dashboard_empty_filters_csv_and_forecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios 13-16: Empty DB, dashboard filters, CSV export, and forecast/anomaly UI."""
    # 13. Empty database
    empty_db = tmp_path / "e2e_empty.db"
    AnimalMonitoringDB(db_path=empty_db)
    monkeypatch.setenv("ANIMAL_MONITOR_DB_PATH", str(empty_db))
    at_empty = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at_empty.run()
    assert not at_empty.exception
    assert any("0 recorded video sessions" in m.value for m in at_empty.info)

    # Populate a 6-session temporary DB for Scenarios 14-16
    rich_db = tmp_path / "e2e_rich.db"
    db = AnimalMonitoringDB(db_path=rich_db)
    zones = [
        ZoneDefinition("z_left", "Left Zone", [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)], True, (255, 0, 0)),
        ZoneDefinition("z_right", "Right Zone", [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)], True, (0, 255, 0)),
    ]
    specs = [
        ("2026-12-01T08:00:00Z", [("dog", "z_left", 0.90), ("cat", "z_right", 0.45)]),
        ("2026-12-02T14:00:00Z", [("dog", "z_left", 0.85), ("dog", "z_left", 0.82)]),
        ("2026-12-03T19:00:00Z", [("cat", "z_right", 0.78), ("bird", "z_right", 0.52)]),
        ("2026-12-04T09:00:00Z", [("dog", "z_left", 0.88), ("cat", "z_right", 0.75)]),
        ("2026-12-05T15:00:00Z", [("dog", "z_left", 0.91), ("horse", "z_left", 0.65)]),
        ("2026-12-06T20:00:00Z", [("dog", "z_left", 0.92)] * 8),
    ]
    for idx, (rec_at, evs) in enumerate(specs, start=1):
        sid = db.create_session(f"e2e_{idx}.mp4", 60.0, "yolo26n.pt", recorded_at=rec_at)
        zm = db.save_zones(sid, zones)
        db.save_events(
            sid,
            [
                {
                    "ts_s": float(k + 1),
                    "class": cls,
                    "track_id": k + 1,
                    "zone_id": zid,
                    "confidence": conf,
                }
                for k, (cls, zid, conf) in enumerate(evs)
            ],
            zone_id_map=zm,
        )

    monkeypatch.setenv("ANIMAL_MONITOR_DB_PATH", str(rich_db))
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # 14. Dashboard filters (class filter + zone filter + min confidence)
    at.multiselect("sidebar_animal_classes").set_value(["dog", "cat"]).run()
    assert not at.exception
    at.multiselect("sidebar_monitoring_zones").set_value(["Left Zone"]).run()
    assert not at.exception
    at.slider("sidebar_min_confidence").set_value(0.80).run()
    assert not at.exception

    # Reset filters cleanly
    at.multiselect("sidebar_animal_classes").set_value(["bird", "cat", "dog", "horse", "cow"]).run()
    at.multiselect("sidebar_monitoring_zones").set_value(["Left Zone", "Right Zone"]).run()
    at.slider("sidebar_min_confidence").set_value(0.0).run()
    assert not at.exception

    # 15. CSV export (verify download button rendered & CSV table structure matches DB)
    dl_buttons = at.get("download_button")
    assert len(dl_buttons) == 1
    assert dl_buttons[0].label == "Download Filtered Events CSV"
    all_ev = AnimalActivityAnalytics(db_path=rich_db).load_data()[2]
    csv_text = prepare_review_table(all_ev, sort_by="Confidence", ascending=True).to_csv(index=False)
    parsed_rows = list(csv.DictReader(csv_text.splitlines()))
    assert len(parsed_rows) == len(all_ev)

    # 16. Forecast and anomaly dashboard controls
    at.radio("forecast_granularity").set_value("Recorded Time Buckets").run()
    assert not at.exception
    at.selectbox("forecast_bucket_freq").set_value("1D").run()
    assert not at.exception
    at.slider("forecast_horizon").set_value(5).run()
    assert not at.exception
    at.slider("forecast_z_threshold").set_value(2.0).run()
    assert not at.exception
    assert not any("Insufficient Historical Data" in m.value for m in at.info)
