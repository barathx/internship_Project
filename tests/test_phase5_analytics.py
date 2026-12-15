"""Phase 5 unit tests for SQLite-backed Pandas/NumPy animal activity analytics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analytics import (
    AnimalActivityAnalytics,
    activity_by_time_block,
    activity_timeline,
    appearances_by_class,
    appearances_by_zone,
    average_confidence,
    compare_sessions,
    confidence_distribution,
    confidence_summary_stats,
    low_confidence_events,
    most_frequent_animal,
    total_appearances,
)
from src.database import AnimalMonitoringDB
from src.zone_counter import ZoneDefinition


def _build_populated_db(db_path: Path) -> AnimalMonitoringDB:
    """Create a deterministic SQLite DB with two sessions across different time blocks."""
    db = AnimalMonitoringDB(db_path=db_path)
    zones = [
        ZoneDefinition(
            zone_id="zone_left",
            name="Left Porch",
            polygon=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
            normalized=True,
            color_bgr=(255, 180, 0),
        ),
        ZoneDefinition(
            zone_id="zone_right",
            name="Right Pasture",
            polygon=[(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
            normalized=True,
            color_bgr=(80, 200, 120),
        ),
    ]

    # Session 1: Morning (08:30 UTC), 60s, 3 events (2 dogs, 1 cat)
    s1 = db.create_session(
        source_file="morning_clip.mp4",
        duration_s=60.0,
        model_version="yolo26n.pt",
        recorded_at="2026-12-10T08:30:00Z",
    )
    z1 = db.save_zones(s1, zones)
    db.save_events(
        s1,
        [
            {"ts_s": 5.0, "class": "dog", "track_id": 1, "zone_id": "zone_left", "confidence": 0.90},
            {"ts_s": 25.0, "class": "dog", "track_id": 2, "zone_id": "zone_left", "confidence": 0.50},
            {"ts_s": 40.0, "class": "cat", "track_id": 3, "zone_id": "zone_right", "confidence": 0.80},
        ],
        zone_id_map=z1,
    )

    # Session 2: Evening (19:15 UTC), 120s, 2 events (1 bird, 1 dog)
    s2 = db.create_session(
        source_file="evening_clip.mp4",
        duration_s=120.0,
        model_version="yolo26n.pt",
        recorded_at="2026-12-10T19:15:00Z",
    )
    z2 = db.save_zones(s2, zones)
    db.save_events(
        s2,
        [
            {"ts_s": 10.0, "class": "bird", "track_id": 1, "zone_id": "zone_right", "confidence": 0.45},
            {"ts_s": 70.0, "class": "dog", "track_id": 2, "zone_id": "zone_right", "confidence": 0.85},
        ],
        zone_id_map=z2,
    )

    # Session 3: Afternoon (14:00 UTC), 30s, 0 events
    s3 = db.create_session(
        source_file="empty_clip.mp4",
        duration_s=30.0,
        model_version="yolo26n.pt",
        recorded_at="2026-12-10T14:00:00Z",
    )
    db.save_zones(s3, zones)

    return db


def test_total_appearances_and_class_counts(tmp_path: Path) -> None:
    """Tests 1 & 2: Total appearances and per-class breakdown match stored events."""
    _build_populated_db(tmp_path / "analytics.db")
    analytics = AnimalActivityAnalytics(db_path=tmp_path / "analytics.db")
    _, _, events_df = analytics.load_data()

    assert total_appearances(events_df) == 5

    by_cls = appearances_by_class(events_df)
    counts = dict(zip(by_cls["animal_class"], by_cls["count"]))
    assert counts == {"dog": 3, "cat": 1, "bird": 1, "horse": 0, "cow": 0}
    assert by_cls["percentage"].sum() == pytest.approx(100.0, abs=0.05)


def test_most_frequent_animal_and_ties(tmp_path: Path) -> None:
    """Test 3: Identify most frequently observed animal and handle ties."""
    _build_populated_db(tmp_path / "analytics.db")
    analytics = AnimalActivityAnalytics(db_path=tmp_path / "analytics.db")
    _, _, events_df = analytics.load_data()

    top = most_frequent_animal(events_df)
    assert top["animal_class"] == "dog"
    assert top["count"] == 3
    assert top["share_pct"] == pytest.approx(60.0)
    assert top["tied_classes"] == ["dog"]

    # Tie case
    tied_df = pd.DataFrame({"class": ["cat", "bird"]})
    tied = most_frequent_animal(tied_df)
    assert tied["count"] == 1
    assert tied["tied_classes"] == ["bird", "cat"]


def test_timeline_generation_both_modes(tmp_path: Path) -> None:
    """Test 4: Timeline generation works for wall-clock and relative video seconds."""
    _build_populated_db(tmp_path / "analytics.db")
    analytics = AnimalActivityAnalytics(db_path=tmp_path / "analytics.db")
    _, _, events_df = analytics.load_data()

    wall_tl = activity_timeline(events_df, mode="wall_clock", freq="1h")
    assert wall_tl["count"].sum() == 5
    assert len(wall_tl) == 2  # 08:00 UTC hour and 19:00 UTC hour

    sec_tl = activity_timeline(events_df, mode="video_seconds", bin_seconds=30.0)
    assert sec_tl["count"].sum() == 5
    assert set(sec_tl["time_bucket"].tolist()) == {0.0, 30.0, 60.0}


def test_time_block_analysis(tmp_path: Path) -> None:
    """Test 5: Events map accurately to Morning, Afternoon, Evening, and Night."""
    _build_populated_db(tmp_path / "analytics.db")
    analytics = AnimalActivityAnalytics(db_path=tmp_path / "analytics.db")
    _, _, events_df = analytics.load_data()

    blocks_df = activity_by_time_block(events_df)
    block_counts = dict(zip(blocks_df["time_block"], blocks_df["count"]))
    assert block_counts == {
        "Morning": 3,
        "Afternoon": 0,
        "Evening": 2,
        "Night": 0,
    }
    assert blocks_df["percentage"].sum() == pytest.approx(100.0, abs=0.05)


def test_zone_wise_analysis(tmp_path: Path) -> None:
    """Test 6: Zone-wise counts and mean confidence aggregate accurately."""
    _build_populated_db(tmp_path / "analytics.db")
    analytics = AnimalActivityAnalytics(db_path=tmp_path / "analytics.db")
    _, zones_df, events_df = analytics.load_data()

    by_zone = appearances_by_zone(events_df, zones_df=zones_df)
    zone_counts = dict(zip(by_zone["zone_name"], by_zone["count"]))
    assert zone_counts == {"Right Pasture": 3, "Left Porch": 2}
    assert by_zone["percentage"].sum() == pytest.approx(100.0, abs=0.05)


def test_confidence_metrics_and_low_confidence_events(tmp_path: Path) -> None:
    """Tests 7 & 8: Average confidence, distribution, and low-confidence filtering."""
    _build_populated_db(tmp_path / "analytics.db")
    analytics = AnimalActivityAnalytics(db_path=tmp_path / "analytics.db")
    _, _, events_df = analytics.load_data()

    # Mean of [0.90, 0.50, 0.80, 0.45, 0.85] = 3.50 / 5 = 0.70
    assert average_confidence(events_df) == pytest.approx(0.70, abs=1e-4)

    stats = confidence_summary_stats(events_df)
    assert stats["min"] == pytest.approx(0.45)
    assert stats["max"] == pytest.approx(0.90)

    dist = confidence_distribution(events_df)
    assert dist["count"].sum() == 5

    low_df = low_confidence_events(events_df, threshold=0.60)
    assert len(low_df) == 2
    assert low_df["confidence"].tolist() == pytest.approx([0.45, 0.50])


def test_empty_database_and_invalid_values_handled_gracefully(tmp_path: Path) -> None:
    """Test 9: Empty SQLite DB and malformed/missing values do not crash analytics."""
    empty_db = tmp_path / "empty.db"
    analytics = AnimalActivityAnalytics(db_path=empty_db)
    report = analytics.generate_summary_report()

    assert report["total_appearances"] == 0
    assert report["most_frequent_animal"]["animal_class"] is None
    assert report["average_confidence"] == 0.0
    assert report["timeline"].empty
    assert report["low_confidence_events"].empty
    assert report["session_comparison"].empty
    assert report["time_blocks"]["count"].sum() == 0

    # Malformed rows in an ad-hoc DataFrame (invalid class, confidence, or timestamp)
    dirty_df = pd.DataFrame(
        {
            "class": ["dog", None, "  ", "cat"],
            "confidence": ["not-a-number", 1.5, 0.30, 0.40],
            "ts_s": ["bad", 2.0, 3.0, 4.0],
            "recorded_at": [
                "invalid-date",
                "2026-12-10T10:00:00Z",
                "2026-12-10T10:00:00Z",
                "2026-12-10T10:00:00Z",
            ],
        }
    )
    assert average_confidence(dirty_df) == pytest.approx(0.40)
    assert len(low_confidence_events(dirty_df, threshold=0.50)) == 1


def test_session_comparison(tmp_path: Path) -> None:
    """Test 10: Session comparison table accurately summarizes all sessions."""
    _build_populated_db(tmp_path / "analytics.db")
    analytics = AnimalActivityAnalytics(db_path=tmp_path / "analytics.db")
    sessions_df, _, events_df = analytics.load_data()

    comp = compare_sessions(sessions_df, events_df)
    assert len(comp) == 3

    s1 = comp[comp["session_id"] == 1].iloc[0]
    assert int(s1["total_appearances"]) == 3
    assert s1["most_frequent_class"] == "dog"
    assert float(s1["appearances_per_min"]) == pytest.approx(3.0)

    s3 = comp[comp["session_id"] == 3].iloc[0]
    assert int(s3["total_appearances"]) == 0
    assert s3["most_frequent_class"] is None
    assert float(s3["avg_confidence"]) == 0.0
