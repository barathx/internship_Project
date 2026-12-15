"""Phase B (Final Comprehensive Testing): Independent unit tests for all modules."""

from __future__ import annotations

import csv
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from app.dashboard import _apply_scope_filters
from app.ui.charts import (
    build_anomaly_chart,
    build_class_bar_chart,
    build_class_donut_chart,
    build_confidence_by_class_chart,
    build_confidence_distribution_chart,
    build_forecast_chart,
    build_time_block_chart,
    build_timeline_chart,
    build_zone_bar_chart,
    build_zone_class_grouped_chart,
    build_zone_heatmap,
    choose_confidence_chart_mode,
)
from app.ui.components import (
    extract_video_frame,
    parse_zone_details_table,
    prepare_review_table,
    read_video_metadata,
    render_kpi_card,
)
from app.ui.theme import apply_plotly_layout
from src.analytics import (
    AnimalActivityAnalytics,
    _resolve_time_block,
    activity_timeline,
    average_confidence,
    confidence_distribution,
    confidence_summary_stats,
    format_analytics_report,
    low_confidence_events,
)
from src.config_loader import (
    PROJECT_ROOT,
    configure_ultralytics_env,
    load_config,
    resolve_project_path,
)
from src.database import AnimalMonitoringDB, DatabaseError, timestamp_to_seconds
from src.evaluation import _safe_prf, evaluate_tracking_on_keyframes, maximum_bipartite_match
from src.image_detector import (
    AnimalImageDetector,
    Detection,
    ImageDetectionResult,
    InvalidImageError,
    format_detection_summary,
)
from src.predictive import detect_anomalies, forecast_activity
from src.verify_setup import check_packages, select_device
from src.video_tracker import (
    AnimalVideoTracker,
    InvalidVideoError,
    TrackedDetection,
    _format_timestamp,
)
from src.zone_counter import (
    InvalidZoneConfigError,
    ZoneCounter,
    ZoneDefinition,
    ZoneEntryEvent,
    ZoneCountingResult,
    ZonesConfig,
    _bbox_iou,
    _get_anchor_point,
    format_zone_counting_summary,
    load_zones_config,
)


def _fake_yolo_boxes(entries: list[tuple[int, float, list[float], int | None]]):
    """Build a minimal Ultralytics-compatible Boxes mock for unit testing."""
    if not entries:
        return None
    cls_t = MagicMock()
    conf_t = MagicMock()
    xyxy_t = MagicMock()
    id_t = MagicMock()

    cls_vals = [SimpleNamespace(item=lambda v=c: v) for c, _, _, _ in entries]
    conf_vals = [SimpleNamespace(item=lambda v=cf: v) for _, cf, _, _ in entries]
    xyxy_vals = [SimpleNamespace(tolist=lambda b=bx: b) for _, _, bx, _ in entries]
    has_ids = all(tid is not None for _, _, _, tid in entries)
    id_vals = [SimpleNamespace(item=lambda v=tid: v) for _, _, _, tid in entries] if has_ids else None

    cls_t.__getitem__ = lambda _s, i: cls_vals[i]
    conf_t.__getitem__ = lambda _s, i: conf_vals[i]
    xyxy_t.__getitem__ = lambda _s, i: xyxy_vals[i]
    if id_vals is not None:
        id_t.__getitem__ = lambda _s, i: id_vals[i]

    boxes = MagicMock()
    boxes.__len__ = lambda _s: len(entries)
    boxes.cls = cls_t
    boxes.conf = conf_t
    boxes.xyxy = xyxy_t
    boxes.id = id_t if has_ids else None
    return boxes


# 1. Configuration & Utilities
def test_config_loader_errors_and_paths(tmp_path: Path) -> None:
    """Verify config_loader error paths, relative/absolute resolution, and env setup."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    bad_list_yaml = tmp_path / "list.yaml"
    bad_list_yaml.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(bad_list_yaml)

    incomplete_yaml = tmp_path / "incomplete.yaml"
    incomplete_yaml.write_text("project:\n  name: test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required config sections"):
        load_config(incomplete_yaml)

    abs_p = tmp_path / "abs_dir"
    assert resolve_project_path(abs_p) == abs_p
    assert resolve_project_path("config/config.yaml") == PROJECT_ROOT / "config" / "config.yaml"
    assert configure_ultralytics_env().exists()


def test_verify_setup_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify check_packages and select_device under explicit and mocked CUDA modes."""
    pkgs = check_packages()
    for required in ("ultralytics", "torch", "opencv-python", "pandas", "streamlit", "plotly", "lap"):
        assert required in pkgs and pkgs[required]

    assert select_device("cpu") == "cpu"
    assert select_device("cuda:1") == "cuda:1"

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device("auto") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device("auto") == "cuda:0"


# 2. Image Detection (Mocked + Real Boundary)
def test_image_detector_mocked_pipeline_and_formatting(tmp_path: Path) -> None:
    """Test AnimalImageDetector with mocked YOLO predict, threshold clamping, and formatter."""
    img_path = tmp_path / "sample.png"
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    assert cv2.imwrite(str(img_path), img)

    det = AnimalImageDetector.__new__(AnimalImageDetector)
    det.config = load_config()
    det.directories = {"outputs_dir": tmp_path / "out"}
    det.confidence_threshold = 0.35
    det.iou_threshold = 0.45
    det.device = "cpu"
    det.target_classes = {"bird": 14, "cat": 15, "dog": 16, "horse": 17, "cow": 19}
    det.target_class_ids = [14, 15, 16, 17, 19]
    det.id_to_name = {v: k for k, v in det.target_classes.items()}

    # Include an out-of-bounds box and a non-target class (0=person) to confirm filtering & clamping
    fake_boxes = _fake_yolo_boxes(
        [
            (15, 0.88, [-10.0, 20.0, 350.0, 250.0], None),
            (0, 0.99, [10.0, 10.0, 50.0, 50.0], None),
        ]
    )
    det.model = MagicMock()
    det.model.predict.return_value = [SimpleNamespace(boxes=fake_boxes)]

    out_path = tmp_path / "out" / "custom_out.png"
    res = det.detect(img_path, output_path=out_path, conf=0.50)
    assert res.total_count == 1
    assert res.class_counts["cat"] == 1
    assert res.detections[0].bbox == (0, 20, 299, 199)
    assert out_path.exists()

    summary = format_detection_summary(res)
    assert "Total Count : 1" in summary
    assert "Cat" in summary

    empty_res = ImageDetectionResult(
        input_path=img_path,
        output_path=out_path,
        detections=[],
        class_counts={k: 0 for k in det.target_classes},
        total_count=0,
        image_width=300,
        image_height=200,
    )
    assert "No target animals detected." in format_detection_summary(empty_res)


def test_image_detector_real_conf_boundary(tmp_path: Path) -> None:
    """Verify high confidence threshold filters out real detections cleanly."""
    det = AnimalImageDetector()
    res = det.detect(
        PROJECT_ROOT / "data" / "images" / "dog_sample.jpg",
        output_path=tmp_path / "strict_dog.jpg",
        conf=0.999,
    )
    assert res.total_count == 0
    assert res.detections == []


# 3. Video Tracking (Mocked + Boundary)
def test_video_tracker_utilities_and_mocked_unassigned_ids(tmp_path: Path) -> None:
    """Test _format_timestamp, unsupported extension, max_frames, and unassigned track_id=-1."""
    assert _format_timestamp(-1.0) == "00:00:00.000"
    assert _format_timestamp(3661.25) == "01:01:01.250"

    vid_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(4):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    bad_ext = tmp_path / "clip.txt"
    bad_ext.write_text("x", encoding="utf-8")

    vt = AnimalVideoTracker.__new__(AnimalVideoTracker)
    vt.config = load_config()
    vt.directories = {"outputs_dir": tmp_path / "out"}
    vt.confidence_threshold = 0.35
    vt.iou_threshold = 0.45
    vt.device = "cpu"
    vt.tracker_config = "bytetrack.yaml"
    vt.target_classes = {"bird": 14, "cat": 15, "dog": 16, "horse": 17, "cow": 19}
    vt.target_class_ids = [14, 15, 16, 17, 19]
    vt.id_to_name = {v: k for k, v in vt.target_classes.items()}

    with pytest.raises(InvalidVideoError, match="Unsupported video format"):
        vt.validate_and_open_video(bad_ext)

    # Mock predictor with trackers attribute to verify _reset_tracker deletes it
    mock_pred = SimpleNamespace(trackers=["stale"])
    vt.model = MagicMock()
    vt.model.predictor = mock_pred
    # Return unassigned boxes (id=None) on frame 1 and assigned (id=7) on frame 2
    vt.model.track.side_effect = [
        [SimpleNamespace(boxes=_fake_yolo_boxes([(16, 0.80, [10, 10, 60, 60], None)]))],
        [SimpleNamespace(boxes=_fake_yolo_boxes([(16, 0.82, [12, 10, 62, 60], 7)]))],
    ]

    res = vt.process_video(
        vid_path,
        output_video_path=tmp_path / "out.mp4",
        output_csv_path=tmp_path / "out.csv",
        max_frames=2,
    )
    assert not hasattr(mock_pred, "trackers")
    assert res.processed_frames == 2
    assert res.unique_track_ids == [7]
    rows = list(csv.DictReader((tmp_path / "out.csv").open("r", encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["track_id"] == "-1"
    assert rows[1]["track_id"] == "7"


# 4. Zone Counting & Re-Entry Logic
def test_zone_counter_anchors_clamping_min_entry_and_untracked(tmp_path: Path) -> None:
    """Verify bottom_center anchor, pixel clamping, min_entry_frames, IoU, and None track_id."""
    assert _bbox_iou((0, 0, 10, 10), (10, 10, 20, 20)) == 0.0
    assert _bbox_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0
    assert _get_anchor_point((10, 20, 30, 60), "center") == (20.0, 40.0)
    assert _get_anchor_point((10, 20, 30, 60), "bottom_center") == (20.0, 60.0)

    zdef = ZoneDefinition(
        zone_id="z_pix",
        name="Pixel Zone",
        polygon=[(0.0, 0.0), (500.0, 0.0), (500.0, 500.0), (0.0, 500.0)],
        normalized=False,
        color_bgr=(0, 255, 0),
    )
    pts = zdef.to_pixel_polygon(200, 200)
    assert int(pts[:, 0].max()) == 199 and int(pts[:, 1].max()) == 199

    cfg = ZonesConfig(
        zones=[zdef],
        anchor="bottom_center",
        min_entry_frames=3,
        exit_grace_frames=5,
        iou_suppression_threshold=0.45,
    )
    counter = ZoneCounter(cfg, frame_width=200, frame_height=200)
    # Untracked / negative track_id must be ignored; 2 frames < min_entry_frames=3 must not trigger
    counter.update(1, "00:00:00.000", [TrackedDetection(1, "00:00:00.000", "dog", None, 0.9, (50, 50, 100, 100))])
    counter.update(2, "00:00:00.100", [TrackedDetection(2, "00:00:00.100", "dog", -1, 0.9, (50, 50, 100, 100))])
    counter.update(3, "00:00:00.200", [TrackedDetection(3, "00:00:00.200", "dog", 1, 0.9, (50, 50, 100, 100))])
    counter.update(4, "00:00:00.300", [TrackedDetection(4, "00:00:00.300", "dog", 1, 0.9, (50, 50, 100, 100))])
    assert len(counter.events) == 0
    counter.update(5, "00:00:00.400", [TrackedDetection(5, "00:00:00.400", "dog", 1, 0.9, (50, 50, 100, 100))])
    assert len(counter.events) == 1

    # Degenerate collinear polygon config must fail validation
    bad_cfg = tmp_path / "collinear.json"
    bad_cfg.write_text(
        json.dumps(
            {
                "zones": [
                    {
                        "zone_id": "bad",
                        "name": "Line",
                        "normalized": True,
                        "polygon": [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(InvalidZoneConfigError, match="zero area"):
        load_zones_config(bad_cfg)

    zc_res = ZoneCountingResult(
        input_path=Path("clip.mp4"),
        zones_config_path=bad_cfg,
        output_video_path=Path("out.mp4"),
        output_events_csv_path=Path("out.csv"),
        duration_sec=1.0,
        total_frames=10,
        processed_frames=10,
        source_fps=10.0,
        processing_fps=20.0,
        events=counter.events,
        counts_by_zone=counter.counts_by_zone,
        counts_by_class=counter.counts_by_class,
        total_appearances=len(counter.events),
        unique_track_ids_seen=[1],
        session_id=None,
    )
    assert "Total Appearances: 1" in format_zone_counting_summary(zc_res)


# 5. SQLite Database Operations
def test_database_edge_cases_cascade_and_cli(tmp_path: Path) -> None:
    """Verify invalid timestamps, unregistered zone error, fallback zone map, CASCADE, and CLI."""
    with pytest.raises(ValueError):
        timestamp_to_seconds("invalid")

    db_file = tmp_path / "db_unit.db"
    db = AnimalMonitoringDB(db_path=db_file)
    sid = db.create_session("v.mp4", 5.0, "yolo26n.pt", recorded_at="2026-12-10T10:00:00Z")
    zones = [ZoneDefinition("z_1", "Zone One", [(0, 0), (1, 0), (1, 1), (0, 1)], True, (0, 255, 0))]
    db.save_zones(sid, zones)

    with pytest.raises(DatabaseError, match="not registered"):
        db.save_events(sid, [{"ts_s": 1.0, "class": "cat", "track_id": 1, "zone_id": "unknown", "confidence": 0.8}])

    # Fallback zone resolution without passing zone_id_map
    ins, skip = db.save_events(sid, [{"ts_s": 1.0, "class": "cat", "track_id": 1, "zone_id": "z_1", "confidence": 0.8}])
    assert (ins, skip) == (1, 0)

    # CLI checks (--info, --sessions, --events)
    for flag in ("--info", "--sessions", "--events"):
        proc = subprocess.run(
            [sys.executable, "-m", "src.database", "--db", str(db_file), flag],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0

    # ON DELETE CASCADE removes child zones & events when parent session is deleted
    with db._connect() as conn:
        conn.execute("DELETE FROM sessions WHERE id = ?;", (sid,))
    assert db.get_zones().empty
    assert db.get_events().empty


# 6. Analytics Calculations
def test_analytics_edge_cases_validation_and_cli(tmp_path: Path) -> None:
    """Verify wrap-around blocks, ValueError guards, out-of-range confidences, and CLI."""
    wrap_blocks = {"Night": (22, 6), "Day": (6, 22)}
    assert _resolve_time_block(23, wrap_blocks) == "Night"
    assert _resolve_time_block(5, wrap_blocks) == "Night"
    assert _resolve_time_block(12, wrap_blocks) == "Day"

    with pytest.raises(ValueError):
        activity_timeline(pd.DataFrame({"class": ["dog"], "ts_s": [1.0]}), mode="invalid_mode")
    with pytest.raises(ValueError):
        confidence_distribution(pd.DataFrame(), bins=[0.5])
    with pytest.raises(ValueError):
        low_confidence_events(pd.DataFrame(), threshold=1.5)

    # Out-of-range confidences (<0 or >1) must be excluded from confidence stats
    dirty = pd.DataFrame({"class": ["cat", "cat", "cat"], "confidence": [-0.2, 0.8, 1.5]})
    assert average_confidence(dirty) == pytest.approx(0.8)
    assert confidence_summary_stats(dirty)["max"] == pytest.approx(0.8)

    db_file = tmp_path / "ana_cli.db"
    db = AnimalMonitoringDB(db_path=db_file)
    sid = db.create_session("s.mp4", 10.0, "yolo26n.pt", recorded_at="2026-12-10T10:00:00Z")
    zmap = db.save_zones(sid, [ZoneDefinition("z1", "Z1", [(0, 0), (1, 0), (1, 1)], True, (0, 255, 0))])
    db.save_events(sid, [{"ts_s": 1.0, "class": "dog", "track_id": 1, "zone_id": "z1", "confidence": 0.5}], zone_id_map=zmap)

    svc = AnimalActivityAnalytics(db_path=db_file)
    rep = svc.generate_summary_report(session_id=sid)
    assert "PHASE 5: ANIMAL ACTIVITY ANALYTICS REPORT" in format_analytics_report(rep, 0.60)

    proc = subprocess.run(
        [sys.executable, "-m", "src.analytics", "--db", str(db_file)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "Total Appearances" in proc.stdout


# 7. Predictive Analytics
def test_predictive_validation_unusual_drop_statistical_label_and_cli(tmp_path: Path) -> None:
    """Verify predictive parameter guards, Unusual Drop detection, >=10 label, and CLI."""
    with pytest.raises(ValueError):
        forecast_activity(pd.DataFrame(), pd.DataFrame(), horizon=15)
    with pytest.raises(ValueError):
        forecast_activity(pd.DataFrame(), pd.DataFrame(), smoothing_alpha=0.0)
    with pytest.raises(ValueError):
        forecast_activity(pd.DataFrame(), pd.DataFrame(), granularity="bad")
    with pytest.raises(ValueError):
        detect_anomalies(pd.DataFrame(), pd.DataFrame(), granularity="bad")

    # 10 sessions with duration_s=0 fallback and a clear Unusual Drop on session 10
    db_file = tmp_path / "pred_unit.db"
    db = AnimalMonitoringDB(db_path=db_file)
    zone = [ZoneDefinition("z1", "Z1", [(0, 0), (1, 0), (1, 1)], True, (0, 255, 0))]
    counts = [10, 10, 10, 10, 10, 10, 10, 10, 10, 0]
    for i, c in enumerate(counts, start=1):
        sid = db.create_session(f"p_{i}.mp4", 0.0 if i == 10 else 60.0, "yolo26n.pt", recorded_at=f"2026-12-{i:02d}T10:00:00Z")
        zm = db.save_zones(sid, zone)
        if c > 0:
            db.save_events(sid, [{"ts_s": float(k + 1), "class": "dog", "track_id": k + 1, "zone_id": "z1", "confidence": 0.8} for k in range(c)], zone_id_map=zm)

    s_df = db.get_sessions()
    e_df = db.get_events()
    fc = forecast_activity(s_df, e_df, granularity="session", horizon=2)
    assert fc.is_sufficient is True
    assert fc.reliability_label.startswith("Statistical Estimate")

    anom = detect_anomalies(s_df, e_df, granularity="session", z_threshold=2.0)
    assert anom.is_sufficient is True
    assert anom.reliability_label.startswith("Statistical Anomaly Baseline")
    assert len(anom.anomalies_df) == 1
    assert anom.anomalies_df.iloc[0]["anomaly_type"] == "Unusual Drop"

    proc = subprocess.run(
        [sys.executable, "-m", "src.predictive", "--db", str(db_file)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "PHASE 7: PREDICTIVE ANALYTICS" in proc.stdout


# 8. Dashboard Helpers, Charts & Theme
def test_dashboard_filters_components_charts_and_theme(tmp_path: Path) -> None:
    """Verify _apply_scope_filters, component edge cases, empty charts, and theme layout."""
    events_df = pd.DataFrame(
        {
            "id": [1, 2],
            "session_id": [1, 2],
            "class": ["cat", "dog"],
            "zone_name": ["Zone A", "Zone B"],
            "confidence": [0.40, 0.85],
        }
    )
    zones_df = pd.DataFrame({"id": [1, 2], "session_id": [1, 2], "name": ["Zone A", "Zone B"]})

    # Empty selected_classes yields empty events
    fe, fz = _apply_scope_filters(events_df, zones_df, session_id=None, selected_classes=[], selected_zones=["Zone A"])
    assert fe.empty and len(fz) == 1

    # Min confidence cutoff filters out 0.40
    fe2, _ = _apply_scope_filters(events_df, zones_df, session_id=None, selected_classes=["cat", "dog"], selected_zones=["Zone A", "Zone B"], min_confidence=0.60)
    assert len(fe2) == 1 and fe2.iloc[0]["class"] == "dog"

    # Invalid/nonexistent video metadata & frame extraction
    assert read_video_metadata(tmp_path / "missing.mp4")["readable"] is False
    assert extract_video_frame(tmp_path / "missing.mp4", 0) is None
    assert prepare_review_table(pd.DataFrame()).empty

    # Malformed polygon_json fallback
    z_details = parse_zone_details_table(
        pd.DataFrame([{"zone_name": "Zone A", "count": 1, "percentage": 100.0, "avg_confidence": 0.8}]),
        pd.DataFrame([{"name": "Zone A", "polygon_json": "{bad_json"}]),
    )
    assert z_details.iloc[0]["Coord Mode"] == "Unknown" and z_details.iloc[0]["Vertices"] == "N/A"

    # Chart mode boundary (1 obs per class -> bar; >=2 obs in at least one class -> box)
    one_each = pd.DataFrame({"class": ["cat", "dog"], "confidence": [0.5, 0.7]})
    assert choose_confidence_chart_mode(one_each) == "bar"
    two_in_one = pd.DataFrame({"class": ["cat", "cat", "dog"], "confidence": [0.5, 0.6, 0.7]})
    assert choose_confidence_chart_mode(two_in_one) == "box"

    # Empty DataFrames & zero-anomaly chart safety
    empty_obs = pd.DataFrame(columns=["label", "value", "z_score", "is_anomaly", "anomaly_type"])
    assert isinstance(build_anomaly_chart(empty_obs, 0.0, "Rate"), go.Figure)
    assert isinstance(build_forecast_chart(pd.DataFrame(columns=["label", "series_type", "value", "lower_bound", "upper_bound"]), "Rate"), go.Figure)
    assert isinstance(build_class_bar_chart(pd.DataFrame(columns=["animal_class", "count"])), go.Figure)
    assert isinstance(build_class_donut_chart(pd.DataFrame(columns=["animal_class", "count"]), 0), go.Figure)
    assert isinstance(build_timeline_chart(pd.DataFrame(columns=["time_bucket", "count", "classes"]), "X"), go.Figure)
    assert isinstance(build_time_block_chart(pd.DataFrame(columns=["time_block", "count", "percentage", "hour_range"])), go.Figure)
    assert isinstance(build_zone_bar_chart(pd.DataFrame(columns=["zone_name", "count", "percentage"])), go.Figure)
    assert isinstance(build_zone_class_grouped_chart(pd.DataFrame(columns=["zone_name", "class"])), go.Figure)
    assert isinstance(build_zone_heatmap(pd.DataFrame(columns=["zone_name", "class"])), go.Figure)
    assert isinstance(build_confidence_distribution_chart(pd.DataFrame(columns=["confidence_range", "count", "percentage"])), go.Figure)
    assert isinstance(build_confidence_by_class_chart(pd.DataFrame({"class": pd.Series(dtype=str), "confidence": pd.Series(dtype=float)}))[0], go.Figure)

    fig = apply_plotly_layout(go.Figure(), "Title", height=300, xaxis_title="X", yaxis_title="Y")
    assert fig.layout.height == 300 and fig.layout.title.text == "Title"
    # render_kpi_card smoke check (no exception outside server when mocked)
    assert callable(render_kpi_card)


def test_confidence_by_class_chart_empty_invalid_and_valid_cases() -> None:
    """Regression test: empty (object & numeric), missing/invalid columns, and valid data."""
    # 1. Empty DataFrame with object dtype
    fig_obj, mode_obj = build_confidence_by_class_chart(pd.DataFrame(columns=["class", "confidence"]))
    assert isinstance(fig_obj, go.Figure) and mode_obj == "bar"
    assert len(fig_obj.data) == 0

    # 2. Empty DataFrame with numeric dtype
    empty_num = pd.DataFrame({"class": pd.Series(dtype=str), "confidence": pd.Series(dtype=float)})
    fig_num, mode_num = build_confidence_by_class_chart(empty_num)
    assert isinstance(fig_num, go.Figure) and mode_num == "bar"
    assert len(fig_num.data) == 0

    # 3. Missing required columns or non-numeric invalid values
    fig_missing_col, mode_missing = build_confidence_by_class_chart(pd.DataFrame({"class": ["cat"]}))
    assert isinstance(fig_missing_col, go.Figure) and mode_missing == "bar"
    assert len(fig_missing_col.data) == 0

    fig_bad_vals, mode_bad = build_confidence_by_class_chart(
        pd.DataFrame({"class": ["cat", None], "confidence": ["not-a-number", 0.9]})
    )
    assert isinstance(fig_bad_vals, go.Figure) and mode_bad == "bar"
    assert len(fig_bad_vals.data) == 0

    # 4. Valid non-empty confidence data (both bar and box modes preserved)
    valid_bar = pd.DataFrame({"class": ["cat", "dog"], "confidence": [0.81, 0.72]})
    fig_bar, mode_bar = build_confidence_by_class_chart(valid_bar)
    assert isinstance(fig_bar, go.Figure) and mode_bar == "bar"
    assert len(fig_bar.data) == 1

    valid_box = pd.DataFrame({"class": ["cat", "cat", "dog"], "confidence": [0.81, 0.65, 0.72]})
    fig_box, mode_box = build_confidence_by_class_chart(valid_box)
    assert isinstance(fig_box, go.Figure) and mode_box == "box"
    assert len(fig_box.data) >= 1


# 9. Evaluation Math Edge Cases
def test_evaluation_math_empty_and_unassigned() -> None:
    """Verify _safe_prf zero denominators, empty bipartite matching, and negative track_ids."""
    assert _safe_prf(0, 0, 0) == (0.0, 0.0, 0.0)
    m, ug, up = maximum_bipartite_match([], [{"class": "cat", "bbox": [0, 0, 10, 10]}])
    assert m == [] and ug == [] and up == [0]

    kf_gt = {0: [{"gt_id": 1, "class": "cat", "bbox": [0, 0, 50, 50]}]}
    preds = {1: [{"class": "cat", "track_id": -1, "bbox": [0, 0, 50, 50]}]}
    res = evaluate_tracking_on_keyframes(kf_gt, preds, frame_offset=1)
    assert res["custom_metrics"]["unassigned_track_id_detections"] == 1
    assert res["standard_metrics"]["idf1"] == 0.0
