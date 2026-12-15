"""Phase 6 tests for Streamlit dashboard UI helpers, Plotly charts, and AppTest."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.ui.charts import (
    build_class_bar_chart,
    build_class_donut_chart,
    build_confidence_by_class_chart,
    build_confidence_distribution_chart,
    build_time_block_chart,
    build_timeline_chart,
    build_zone_bar_chart,
    build_zone_class_grouped_chart,
    build_zone_heatmap,
    choose_confidence_chart_mode,
)
from app.ui.components import (
    ensure_browser_playable_video,
    extract_video_frame,
    format_busiest_time_block_kpi,
    format_busiest_zone_kpi,
    format_most_observed_kpi,
    match_session_to_video,
    parse_zone_details_table,
    prepare_review_table,
    read_video_metadata,
    resolve_annotated_video_for_session,
)
from src.analytics import (
    activity_by_time_block,
    activity_timeline,
    appearances_by_class,
    appearances_by_zone,
    confidence_distribution,
)
from src.config_loader import PROJECT_ROOT
from src.database import AnimalMonitoringDB


def test_kpi_tie_and_empty_formatting() -> None:
    """Verify KPI formatters handle zero data, single winners, and ties."""
    assert format_most_observed_kpi({"count": 0, "tied_classes": []}) == (
        "None",
        "No appearance events",
    )
    val, sub = format_most_observed_kpi(
        {"animal_class": "cat", "count": 2, "share_pct": 50.0, "tied_classes": ["cat", "dog"]}
    )
    assert val == "Cat / Dog (Tie)"
    assert "2 appearances each" in sub

    tied_blocks = pd.DataFrame(
        [
            {"time_block": "Morning", "hour_range": "06:00-12:00", "count": 3, "percentage": 50.0},
            {"time_block": "Afternoon", "hour_range": "12:00-18:00", "count": 3, "percentage": 50.0},
        ]
    )
    b_val, _ = format_busiest_time_block_kpi(tied_blocks)
    assert b_val == "Morning / Afternoon (Tie)"

    tied_zones = pd.DataFrame(
        [
            {"zone_name": "Zone A", "count": 2, "percentage": 50.0},
            {"zone_name": "Zone B", "count": 2, "percentage": 50.0},
        ]
    )
    z_val, _ = format_busiest_zone_kpi(tied_zones)
    assert z_val == "Zone A / Zone B (Tie)"


def test_video_resolution_and_frame_extraction() -> None:
    """Verify session video lookup, missing video fallback, and OpenCV scrubber."""
    outputs_dir = PROJECT_ROOT / "data" / "outputs"
    resolved = resolve_annotated_video_for_session("data/videos/multi_animals_sample.mp4", outputs_dir)
    assert resolved is not None and resolved.name == "multi_animals_sample_counted.mp4"

    missing = resolve_annotated_video_for_session("data/videos/nonexistent.mp4", outputs_dir)
    assert missing is None

    meta = read_video_metadata(resolved)
    assert meta["readable"] is True
    assert meta["frame_count"] == 45

    rgb = extract_video_frame(resolved, 0)
    assert rgb is not None and rgb.ndim == 3 and rgb.shape[2] == 3


def test_plotly_charts_and_confidence_box_vs_bar_fallback() -> None:
    """Verify Plotly figures and adaptive Box vs Bar fallback for confidence by class."""
    # Single observation per class -> bar chart fallback
    single_obs = pd.DataFrame({"class": ["cat", "dog"], "confidence": [0.81, 0.72]})
    assert choose_confidence_chart_mode(single_obs) == "bar"
    fig_bar, mode_bar = build_confidence_by_class_chart(single_obs)
    assert mode_bar == "bar"
    assert len(fig_bar.data) == 1

    # Multiple observations for a class -> box plot
    multi_obs = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "session_id": [1, 1, 1],
            "ts_s": [0.0, 1.0, 2.0],
            "class": ["cat", "cat", "dog"],
            "zone_name": ["Left", "Right", "Left"],
            "confidence": [0.85, 0.55, 0.72],
            "event_time": pd.to_datetime(
                ["2026-12-10T09:00:00Z", "2026-12-10T09:01:00Z", "2026-12-10T14:00:00Z"],
                utc=True,
            ),
        }
    )
    assert choose_confidence_chart_mode(multi_obs) == "box"
    fig_box, mode_box = build_confidence_by_class_chart(multi_obs)
    assert mode_box == "box"
    assert len(fig_box.data) >= 1

    # Smoke-test remaining chart builders
    by_cls = appearances_by_class(multi_obs)
    assert len(build_class_bar_chart(by_cls).data) == 1
    assert len(build_class_donut_chart(by_cls, 3).data) == 1

    tl = activity_timeline(multi_obs, mode="video_seconds", bin_seconds=1.0)
    assert len(build_timeline_chart(tl, "Video Time (s)", 0.0).data) == 1

    tb = activity_by_time_block(multi_obs)
    assert len(build_time_block_chart(tb).data) == 1

    by_zone = appearances_by_zone(multi_obs)
    assert len(build_zone_bar_chart(by_zone).data) == 1
    assert len(build_zone_class_grouped_chart(multi_obs).data) >= 1
    assert len(build_zone_heatmap(multi_obs, axis_mode="class").data) == 1
    assert len(build_zone_heatmap(multi_obs, axis_mode="time_block").data) == 1
    assert len(build_confidence_distribution_chart(confidence_distribution(multi_obs)).data) == 1


def test_review_table_sorting_and_zone_details() -> None:
    """Verify Review table columns/sorting and zone polygon metadata parsing."""
    events_df = pd.DataFrame(
        {
            "session_id": [2, 1, 1],
            "source_file": ["v2.mp4", "v1.mp4", "v1.mp4"],
            "ts_s": [5.0, 1.0, 2.0],
            "class": ["dog", "cat", "bird"],
            "track_id": [3, 1, 2],
            "zone_name": ["Zone B", "Zone A", "Zone A"],
            "confidence": [0.58, 0.42, 0.51],
        }
    )
    lowest_first = prepare_review_table(events_df, sort_by="Confidence", ascending=True)
    assert list(lowest_first.columns) == [
        "Session ID",
        "Video Source",
        "Timestamp (s)",
        "Animal Class",
        "Track ID",
        "Zone",
        "Confidence",
    ]
    assert lowest_first["Confidence"].tolist() == [0.42, 0.51, 0.58]

    by_cls = prepare_review_table(events_df, sort_by="Animal Class", ascending=True)
    assert by_cls["Animal Class"].tolist() == ["Bird", "Cat", "Dog"]

    zones_df = pd.DataFrame(
        [
            {
                "name": "Zone A",
                "polygon_json": '{"zone_id": "z_a", "normalized": true, "polygon": [[0,0],[1,0],[1,1],[0,1]]}',
            }
        ]
    )
    by_zone = pd.DataFrame(
        [{"zone_name": "Zone A", "count": 2, "percentage": 100.0, "avg_confidence": 0.465}]
    )
    details = parse_zone_details_table(by_zone, zones_df)
    assert details.iloc[0]["Coord Mode"] == "Normalized"
    assert details.iloc[0]["Vertices"] == "4 points"


def test_streamlit_apptest_with_real_database() -> None:
    """Run headless Streamlit AppTest against populated data/animal_monitoring.db."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 5
    assert [t.label for t in at.tabs[:4]] == ["Overview", "Timeline", "Zones", "Review"]
    assert at.tabs[4].label == "Forecast & Anomalies"

    # Sidebar min confidence vs Review threshold independence check
    at.slider("sidebar_min_confidence").set_value(0.80).run()
    assert not at.exception
    assert at.slider("review_low_conf_threshold").value == pytest.approx(0.60)

    # Multi-session Video Seconds guard check in Timeline tab
    at.radio("timeline_axis_mode").set_value("Video Seconds (ts_s)").run()
    assert not at.exception
    assert any("cannot be combined across different sessions" in m.value for m in at.info)


def test_streamlit_apptest_handles_empty_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify dashboard renders friendly informational message on an empty SQLite DB."""
    empty_db = tmp_path / "empty_ui.db"
    AnimalMonitoringDB(db_path=empty_db)

    monkeypatch.setenv("ANIMAL_MONITOR_DB_PATH", str(empty_db))

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert any("0 recorded video sessions" in m.value for m in at.info)


def test_browser_playable_h264_conversion_and_session_matching(tmp_path: Path) -> None:
    """Verify legacy mp4v videos convert to cached H.264 MP4 and match session rows."""
    import cv2

    img = cv2.imread(str(PROJECT_ROOT / "data" / "images" / "dog_sample.jpg"))
    assert img is not None
    h, w = img.shape[:2]

    mp4v_path = tmp_path / "legacy_counted.mp4"
    writer = cv2.VideoWriter(str(mp4v_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for _ in range(5):
        writer.write(img)
    writer.release()

    playable_path, mime_type = ensure_browser_playable_video(mp4v_path)
    assert mime_type == "video/mp4"
    assert playable_path.exists()
    assert b"avc1" in playable_path.read_bytes()

    # Subsequent call reuses cached H.264 preview
    playable_again, _ = ensure_browser_playable_video(mp4v_path)
    assert playable_again == playable_path

    sessions_df = pd.DataFrame(
        [
            {"id": 2, "source_file": "data/videos/no_animals_sample.mp4"},
            {"id": 1, "source_file": "data/videos/multi_animals_sample.mp4"},
        ]
    )
    matched = match_session_to_video(Path("no_animals_sample_counted.mp4"), sessions_df)
    assert matched is not None and int(matched["id"]) == 2


def test_overview_and_timeline_sync_with_sidebar_session_change() -> None:
    """Verify Overview video selector and Timeline filters sync on sidebar session switches."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Switch sidebar Session Scope to #2 (no_animals_sample.mp4)
    at.selectbox("sidebar_session_scope").set_value(2).run()
    assert not at.exception
    assert at.selectbox("overview_video_selector").value.name == "no_animals_sample_counted.mp4"
    assert at.selectbox("timeline_session_filter").value == 2
    assert at.radio("timeline_axis_mode").value == "Video Seconds (ts_s)"

    # Switch sidebar Session Scope to #1 (multi_animals_sample.mp4)
    at.selectbox("sidebar_session_scope").set_value(1).run()
    assert not at.exception
    assert at.selectbox("overview_video_selector").value.name == "multi_animals_sample_counted.mp4"
    assert at.selectbox("timeline_session_filter").value == 1

    # Switch back to All Sessions
    at.selectbox("sidebar_session_scope").set_value(None).run()
    assert not at.exception
    assert at.selectbox("timeline_session_filter").value is None
    assert at.radio("timeline_axis_mode").value == "Wall-Clock Time"
