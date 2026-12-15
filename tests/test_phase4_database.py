"""Phase 4 tests for SQLite database integration and persistence."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.config_loader import PROJECT_ROOT
from src.database import AnimalMonitoringDB, DatabaseError, InvalidSessionError, timestamp_to_seconds
from src.zone_counter import AnimalZoneMonitor, ZoneDefinition, ZoneEntryEvent, load_zones_config

VIDEOS_DIR = PROJECT_ROOT / "data" / "videos"


def _sample_zones() -> list[ZoneDefinition]:
    return [
        ZoneDefinition(
            zone_id="zone_left",
            name="Left Monitoring Zone",
            polygon=[(0.02, 0.08), (0.47, 0.08), (0.47, 0.96), (0.02, 0.96)],
            normalized=True,
            color_bgr=(255, 180, 0),
        ),
        ZoneDefinition(
            zone_id="zone_right",
            name="Right Monitoring Zone",
            polygon=[(0.51, 0.08), (0.98, 0.08), (0.98, 0.96), (0.51, 0.96)],
            normalized=True,
            color_bgr=(80, 200, 120),
        ),
    ]


def _sample_events() -> list[ZoneEntryEvent]:
    return [
        ZoneEntryEvent(
            event_id=1,
            zone_id="zone_right",
            zone_name="Right Monitoring Zone",
            animal_class="cat",
            track_id=1,
            frame_number=1,
            timestamp="00:00:00.000",
            confidence=0.8347,
            bbox=(566, 49, 834, 410),
        ),
        ZoneEntryEvent(
            event_id=2,
            zone_id="zone_left",
            zone_name="Left Monitoring Zone",
            animal_class="dog",
            track_id=2,
            frame_number=16,
            timestamp="00:00:01.000",
            confidence=0.7125,
            bbox=(98, 160, 237, 394),
        ),
    ]


def test_database_and_tables_created_automatically(tmp_path: Path) -> None:
    """Tests 1 & 2: DB file and sessions/zones/events tables with exact columns exist."""
    db_file = tmp_path / "nested" / "animal_monitoring.db"
    db = AnimalMonitoringDB(db_path=db_file)

    assert db_file.exists()
    summary = db.get_table_summary()
    assert set(summary["tables"]) == {"events", "sessions", "zones"}

    with sqlite3.connect(str(db_file)) as conn:
        sessions_cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions);").fetchall()]
        zones_cols = [r[1] for r in conn.execute("PRAGMA table_info(zones);").fetchall()]
        events_cols = [r[1] for r in conn.execute("PRAGMA table_info(events);").fetchall()]

    assert sessions_cols == ["id", "source_file", "recorded_at", "duration_s", "model_version"]
    assert zones_cols == ["id", "session_id", "name", "polygon_json"]
    assert events_cols == ["id", "session_id", "ts_s", "class", "track_id", "zone_id", "confidence"]


def test_session_zone_and_event_insertion_and_duplicate_prevention(tmp_path: Path) -> None:
    """Tests 3, 4, 5 & 6: Insert session, zones, events, and block duplicate events."""
    db_file = tmp_path / "animal_monitoring.db"
    db = AnimalMonitoringDB(db_path=db_file)

    session_id = db.create_session(
        source_file="data/videos/multi_animals_sample.mp4",
        duration_s=3.0,
        model_version="yolo26n.pt",
        recorded_at="2026-12-10T14:45:00Z",
    )
    assert session_id == 1

    zone_map = db.save_zones(session_id, _sample_zones())
    assert "zone_left" in zone_map and "zone_right" in zone_map

    events = _sample_events()
    inserted_1, skipped_1 = db.save_events(session_id, events, zone_id_map=zone_map)
    assert (inserted_1, skipped_1) == (2, 0)

    # Attempting to insert the exact same events again must be safely ignored
    inserted_2, skipped_2 = db.save_events(session_id, events, zone_id_map=zone_map)
    assert (inserted_2, skipped_2) == (0, 2)

    all_events = db.get_events(session_id=session_id)
    assert len(all_events) == 2


def test_retrieve_session_history_and_filter_events(tmp_path: Path) -> None:
    """Tests 7 & 8: Retrieve session history DataFrame and filter events by class & zone."""
    db = AnimalMonitoringDB(db_path=tmp_path / "animal_monitoring.db")

    s1 = db.create_session("video1.mp4", 3.0, "yolo26n.pt")
    zmap1 = db.save_zones(s1, _sample_zones())
    db.save_events(s1, _sample_events(), zone_id_map=zmap1)

    s2 = db.create_session("video2.mp4", 2.0, "yolo26n.pt")
    db.save_zones(s2, _sample_zones())

    sessions_df = db.get_sessions()
    assert isinstance(sessions_df, pd.DataFrame)
    assert len(sessions_df) == 2
    row_s1 = sessions_df[sessions_df["id"] == s1].iloc[0]
    assert int(row_s1["zone_count"]) == 2
    assert int(row_s1["event_count"]) == 2

    # Filter by animal class
    dogs_df = db.get_events(session_id=s1, animal_class="DOG")
    assert len(dogs_df) == 1
    assert dogs_df.iloc[0]["class"] == "dog"
    assert float(dogs_df.iloc[0]["ts_s"]) == pytest.approx(1.0)

    # Filter by zone config key, zone name, and DB integer zone_id
    by_key = db.get_events(session_id=s1, zone="zone_right")
    by_name = db.get_events(session_id=s1, zone="Right Monitoring Zone")
    by_id = db.get_events(session_id=s1, zone=zmap1["zone_right"])
    assert len(by_key) == len(by_name) == len(by_id) == 1
    assert by_key.iloc[0]["class"] == "cat"


def test_invalid_session_ids_handled_gracefully(tmp_path: Path) -> None:
    """Test 9: Non-existent or invalid session IDs raise InvalidSessionError cleanly."""
    db = AnimalMonitoringDB(db_path=tmp_path / "animal_monitoring.db")
    assert db.get_session(9999) is None
    assert db.get_session(-1) is None

    with pytest.raises(InvalidSessionError):
        db.get_events(session_id=9999)

    with pytest.raises(InvalidSessionError):
        db.get_zones(session_id=9999)

    with pytest.raises(InvalidSessionError):
        db.save_zones(9999, _sample_zones())

    with pytest.raises(InvalidSessionError):
        db.save_events(9999, _sample_events())

    # CLI check for invalid session ID
    proc = subprocess.run(
        [sys.executable, "-m", "src.database", "--db", str(tmp_path / "animal_monitoring.db"), "--events", "--session-id", "9999"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "[ERROR]" in proc.stdout
    assert "Traceback" not in proc.stderr


def test_persistence_across_restarts_and_real_video_integration(tmp_path: Path) -> None:
    """Test 10: Data persists across fresh DB instance + real Phase 3 video integration."""
    db_file = tmp_path / "persist_check.db"
    monitor = AnimalZoneMonitor(db_path=db_file, save_to_db=True)

    result = monitor.process_video(
        VIDEOS_DIR / "multi_animals_sample.mp4",
        output_video_path=tmp_path / "out.mp4",
        output_csv_path=tmp_path / "out.csv",
    )
    assert result.session_id is not None
    assert result.total_appearances == 3

    # Simulate application restart by deleting references and opening a brand-new DB object
    del monitor
    restarted_db = AnimalMonitoringDB(db_path=db_file)

    sessions_df = restarted_db.get_sessions()
    assert len(sessions_df) == 1
    assert int(sessions_df.iloc[0]["id"]) == result.session_id
    assert int(sessions_df.iloc[0]["event_count"]) == 3

    zones_df = restarted_db.get_zones(session_id=result.session_id)
    assert len(zones_df) == 2
    parsed_poly = json.loads(zones_df.iloc[0]["polygon_json"])
    assert "polygon" in parsed_poly

    events_df = restarted_db.get_events(session_id=result.session_id)
    assert len(events_df) == 3
    assert set(events_df["class"].tolist()) == {"cat", "dog"}


def test_timestamp_conversion() -> None:
    """Verify HH:MM:SS.mmm timestamps convert accurately to seconds."""
    assert timestamp_to_seconds("00:00:00.000") == 0.0
    assert timestamp_to_seconds("00:01:02.345") == pytest.approx(62.345)


def test_foreign_key_enforcement_and_connection_cleanup(tmp_path: Path) -> None:
    """Verify FK constraints fail cleanly and SQLite connections close without file locks."""
    db_file = tmp_path / "cleanup_check.db"
    db = AnimalMonitoringDB(db_path=db_file)
    sid = db.create_session("clip.mp4", 3.0, "yolo26n.pt")
    zmap = db.save_zones(sid, _sample_zones())
    db.save_events(sid, _sample_events(), zone_id_map=zmap)

    with pytest.raises(DatabaseError, match="FOREIGN KEY constraint failed"):
        with db._connect() as conn:
            conn.execute(
                "INSERT INTO events (session_id, ts_s, class, track_id, zone_id, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?);",
                (sid, 2.0, "dog", 99, 99999, 0.8),
            )

    # Read queries and confirm file handle is released immediately on Windows
    assert len(db.get_sessions()) == 1
    assert len(db.get_events(session_id=sid)) == 2
    del db
    db_file.unlink()
    assert not db_file.exists()
