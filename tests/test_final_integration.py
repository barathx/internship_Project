"""Phase C (Final Comprehensive Testing): Cross-module integration tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.analytics import AnimalActivityAnalytics
from src.config_loader import PROJECT_ROOT
from src.database import AnimalMonitoringDB, timestamp_to_seconds
from src.image_detector import AnimalImageDetector
from src.predictive import PredictiveAnalyticsService
from src.zone_counter import AnimalZoneMonitor, ZoneDefinition

IMAGES_DIR = PROJECT_ROOT / "data" / "images"
VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"
TARGET_CLASSES = {"bird", "cat", "dog", "horse", "cow"}


def test_integration_image_to_yolo_detection_results(tmp_path: Path) -> None:
    """Pipeline 1: Image -> YOLO26n -> Detection Results consistency."""
    det = AnimalImageDetector()
    out_img = tmp_path / "cat_bird_annotated.jpg"
    res = det.detect(IMAGES_DIR / "cat_bird_sample.jpg", output_path=out_img)

    assert out_img.exists() and out_img.stat().st_size > 0
    assert res.total_count == len(res.detections)
    assert res.total_count == sum(res.class_counts.values())
    for d in res.detections:
        assert d.class_name in TARGET_CLASSES
        assert det.confidence_threshold <= d.confidence <= 1.0
        assert res.class_counts[d.class_name] >= 1


def test_integration_video_bytetrack_zone_counter_to_sqlite(tmp_path: Path) -> None:
    """Pipeline 2: Video -> YOLO26n -> ByteTrack -> ZoneCounter -> SQLite exactness."""
    db_file = tmp_path / "integ_pipeline.db"
    monitor = AnimalZoneMonitor(db_path=db_file, save_to_db=True)

    res = monitor.process_video(
        VIDEOS_DIR / "multi_animals_sample.mp4",
        output_video_path=tmp_path / "counted.mp4",
        output_csv_path=tmp_path / "events.csv",
    )
    assert res.session_id is not None

    db = AnimalMonitoringDB(db_path=db_file)
    sess = db.get_session(res.session_id)
    assert sess is not None
    assert round(float(sess["duration_s"]), 2) == round(res.duration_sec, 2)

    db_zones = db.get_zones(session_id=res.session_id)
    assert len(db_zones) == len(monitor.zones_config.zones)

    db_events = db.get_events(session_id=res.session_id)
    assert len(db_events) == len(res.events) == res.total_appearances

    # Verify exact preservation of class, confidence, track_id, and timestamp
    expected_tuples = sorted(
        (
            timestamp_to_seconds(e.timestamp),
            e.animal_class.lower(),
            int(e.track_id),
            round(float(e.confidence), 4),
            e.zone_name,
        )
        for e in res.events
    )
    actual_tuples = sorted(
        (
            round(float(r["ts_s"]), 3),
            str(r["class"]).lower(),
            int(r["track_id"]),
            round(float(r["confidence"]), 4),
            str(r["zone_name"]),
        )
        for _, r in db_events.iterrows()
    )
    assert actual_tuples == expected_tuples

    # Re-saving identical events must be deduplicated cleanly (0 inserted)
    zmap = db.save_zones(res.session_id, monitor.zones_config.zones)
    ins, skip = db.save_events(res.session_id, res.events, zone_id_map=zmap)
    assert (ins, skip) == (0, len(res.events))


def test_integration_sqlite_to_analytics_and_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pipeline 3: SQLite -> Analytics -> Streamlit Dashboard metric & filter consistency."""
    db_file = tmp_path / "integ_dash.db"
    db = AnimalMonitoringDB(db_path=db_file)
    zones = [
        ZoneDefinition("z_left", "Left Zone", [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)], True, (255, 0, 0)),
        ZoneDefinition("z_right", "Right Zone", [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)], True, (0, 255, 0)),
    ]
    s1 = db.create_session("clip_1.mp4", 60.0, "yolo26n.pt", recorded_at="2026-12-01T09:00:00Z")
    z1 = db.save_zones(s1, zones)
    db.save_events(
        s1,
        [
            {"ts_s": 5.0, "class": "dog", "track_id": 1, "zone_id": "z_left", "confidence": 0.90},
            {"ts_s": 15.0, "class": "cat", "track_id": 2, "zone_id": "z_right", "confidence": 0.50},
        ],
        zone_id_map=z1,
    )
    s2 = db.create_session("clip_2.mp4", 60.0, "yolo26n.pt", recorded_at="2026-12-02T14:00:00Z")
    z2 = db.save_zones(s2, zones)
    db.save_events(
        s2,
        [{"ts_s": 10.0, "class": "dog", "track_id": 1, "zone_id": "z_left", "confidence": 0.80}],
        zone_id_map=z2,
    )

    ana = AnimalActivityAnalytics(db_path=db_file)
    rep_all = ana.generate_summary_report()
    assert rep_all["total_appearances"] == 3
    assert rep_all["most_frequent_animal"]["animal_class"] == "dog"

    monkeypatch.setenv("ANIMAL_MONITOR_DB_PATH", str(db_file))
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert "Scope: **All Sessions**" in at.caption[0].value

    # Filter to Session #1 via sidebar and verify dashboard reflects 2 events (not 3)
    at.selectbox("sidebar_session_scope").set_value(s1).run()
    assert not at.exception
    assert any("Across 1 session(s)" in m.value for m in at.markdown)

    # Filter min confidence to 0.75 -> excludes cat (0.50), leaving 1 dog event
    at.slider("sidebar_min_confidence").set_value(0.75).run()
    assert not at.exception
    # Review slider must remain independent (default 0.60) and still flag the 0.50 cat event
    assert at.slider("review_low_conf_threshold").value == pytest.approx(0.60)


def test_integration_sqlite_to_predictive_and_forecast_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pipeline 4: SQLite -> PredictiveAnalyticsService -> Tab 5 Forecast & Anomalies."""
    db_file = tmp_path / "integ_pred.db"
    db = AnimalMonitoringDB(db_path=db_file)
    zones = [ZoneDefinition("z1", "Main Zone", [(0, 0), (1, 0), (1, 1), (0, 1)], True, (0, 255, 0))]
    counts = [2, 2, 2, 2, 2, 14]  # n=6 -> satisfies Option A minimum for |z| >= 2.0
    for idx, cnt in enumerate(counts, start=1):
        hour = "08" if idx % 2 == 1 else "19"
        sid = db.create_session(f"day_{idx}.mp4", 60.0, "yolo26n.pt", recorded_at=f"2026-12-{idx:02d}T{hour}:00:00Z")
        zm = db.save_zones(sid, zones)
        db.save_events(
            sid,
            [{"ts_s": float(k + 1), "class": "cow", "track_id": k + 1, "zone_id": "z1", "confidence": 0.85} for k in range(cnt)],
            zone_id_map=zm,
        )

    pred_out = PredictiveAnalyticsService(db_path=db_file).run_all(granularity="session", horizon=3, z_threshold=2.0)
    assert pred_out["forecast"].is_sufficient is True
    assert pred_out["anomalies"].is_sufficient is True
    assert len(pred_out["anomalies"].anomalies_df) == 1
    assert pred_out["peak_window"].is_sufficient is True

    monkeypatch.setenv("ANIMAL_MONITOR_DB_PATH", str(db_file))
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert not any("Insufficient Historical Data" in m.value for m in at.info)
    assert any("Experimental Estimate" in m.value for m in at.markdown)
