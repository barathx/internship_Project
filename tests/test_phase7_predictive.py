"""Phase 7 tests for predictive analytics, anomaly detection, and dashboard tab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.ui.charts import build_anomaly_chart, build_forecast_chart
from src.config_loader import PROJECT_ROOT
from src.database import AnimalMonitoringDB
from src.predictive import (
    PredictiveAnalyticsService,
    detect_anomalies,
    forecast_activity,
    predict_peak_time_block,
)
from src.zone_counter import ZoneDefinition


def _build_multi_session_db(
    db_path: Path,
    session_specs: list[tuple[str, float, list[tuple[float, str, float]]]],
) -> AnimalMonitoringDB:
    """Create a temporary SQLite DB with custom chronological sessions and events.

    Each tuple in ``session_specs`` is ``(recorded_at_iso, duration_s, events)``
    where each event is ``(ts_s, animal_class, confidence)``.
    """
    db = AnimalMonitoringDB(db_path=db_path)
    zones = [
        ZoneDefinition(
            zone_id="zone_a",
            name="Zone A",
            polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            normalized=True,
            color_bgr=(255, 180, 0),
        )
    ]

    for idx, (recorded_at, duration_s, ev_list) in enumerate(session_specs, start=1):
        sid = db.create_session(
            source_file=f"session_{idx}.mp4",
            duration_s=duration_s,
            model_version="yolo26n.pt",
            recorded_at=recorded_at,
        )
        zmap = db.save_zones(sid, zones)
        payload = [
            {
                "ts_s": ts_s,
                "class": cls_name,
                "track_id": ev_i + 1,
                "zone_id": "zone_a",
                "confidence": conf,
            }
            for ev_i, (ts_s, cls_name, conf) in enumerate(ev_list)
        ]
        if payload:
            db.save_events(sid, payload, zone_id_map=zmap)
    return db


def test_insufficient_data_blocks_forecasts_and_anomalies(tmp_path: Path) -> None:
    """Empty DB, 2-session DB, and <8 events DB must refuse misleading forecasts."""
    # 1. Empty DB
    empty_svc = PredictiveAnalyticsService(db_path=tmp_path / "empty.db")
    empty_out = empty_svc.run_all()
    assert empty_out["forecast"].is_sufficient is False
    assert empty_out["forecast"].series_df.empty
    assert empty_out["anomalies"].is_sufficient is False
    assert empty_out["peak_window"].is_sufficient is False

    # 2. 2-session DB (like initial production DB)
    _build_multi_session_db(
        tmp_path / "two_sessions.db",
        [
            ("2026-12-01T15:00:00Z", 60.0, [(1.0, "cat", 0.8), (2.0, "dog", 0.7), (3.0, "cat", 0.6)]),
            ("2026-12-02T15:00:00Z", 60.0, []),
        ],
    )
    two_out = PredictiveAnalyticsService(db_path=tmp_path / "two_sessions.db").run_all()
    assert two_out["forecast"].is_sufficient is False
    assert two_out["anomalies"].is_sufficient is False

    # 3. 4 sessions but only 4 total events (< 8 minimum)
    _build_multi_session_db(
        tmp_path / "low_events.db",
        [
            ("2026-12-01T08:00:00Z", 60.0, [(1.0, "dog", 0.8)]),
            ("2026-12-02T08:00:00Z", 60.0, [(1.0, "dog", 0.8)]),
            ("2026-12-03T08:00:00Z", 60.0, [(1.0, "dog", 0.8)]),
            ("2026-12-04T08:00:00Z", 60.0, [(1.0, "dog", 0.8)]),
        ],
    )
    low_out = PredictiveAnalyticsService(db_path=tmp_path / "low_events.db").run_all()
    assert low_out["forecast"].is_sufficient is False
    assert low_out["forecast"].current_events == 4


def test_increasing_decreasing_stable_trends_and_experimental_label(tmp_path: Path) -> None:
    """Verify trend detection, historical/forecast split, uncertainty bounds, & labels."""
    # Increasing sequence across 5 sessions (total 15 events -> Experimental Estimate)
    _build_multi_session_db(
        tmp_path / "inc.db",
        [
            ("2026-12-01T09:00:00Z", 60.0, [(1.0, "dog", 0.8)]),
            ("2026-12-02T09:00:00Z", 60.0, [(1.0, "dog", 0.8), (2.0, "cat", 0.8)]),
            ("2026-12-03T09:00:00Z", 60.0, [(1.0, "dog", 0.8), (2.0, "cat", 0.8), (3.0, "bird", 0.8)]),
            ("2026-12-04T09:00:00Z", 60.0, [(1.0, "dog", 0.8)] * 4),
            ("2026-12-05T09:00:00Z", 60.0, [(1.0, "dog", 0.8)] * 5),
        ],
    )
    inc = PredictiveAnalyticsService(db_path=tmp_path / "inc.db").run_all(horizon=3)
    fc = inc["forecast"]
    assert fc.is_sufficient is True
    assert "Experimental Estimate" in fc.reliability_label
    assert fc.trend_direction == "Increasing"
    assert fc.slope > 0
    assert "95%" not in fc.disclaimer

    hist = fc.series_df[fc.series_df["series_type"] == "Historical"]
    fut = fc.series_df[fc.series_df["series_type"] == "Estimated Forecast"]
    assert len(hist) == 5
    assert len(fut) == 3
    assert (fut["lower_bound"] >= 0.0).all()
    assert (fut["upper_bound"] >= fut["value"]).all()

    # Decreasing sequence
    _build_multi_session_db(
        tmp_path / "dec.db",
        [
            ("2026-12-01T09:00:00Z", 60.0, [(1.0, "cat", 0.8)] * 5),
            ("2026-12-02T09:00:00Z", 60.0, [(1.0, "cat", 0.8)] * 4),
            ("2026-12-03T09:00:00Z", 60.0, [(1.0, "cat", 0.8)] * 3),
            ("2026-12-04T09:00:00Z", 60.0, [(1.0, "cat", 0.8)] * 1),
        ],
    )
    dec = PredictiveAnalyticsService(db_path=tmp_path / "dec.db").run_all()
    assert dec["forecast"].trend_direction == "Decreasing"

    # Flat / Stable sequence
    _build_multi_session_db(
        tmp_path / "flat.db",
        [
            ("2026-12-01T09:00:00Z", 60.0, [(1.0, "horse", 0.9)] * 3),
            ("2026-12-02T09:00:00Z", 60.0, [(1.0, "horse", 0.9)] * 3),
            ("2026-12-03T09:00:00Z", 60.0, [(1.0, "horse", 0.9)] * 3),
            ("2026-12-04T09:00:00Z", 60.0, [(1.0, "horse", 0.9)] * 3),
        ],
    )
    flat = PredictiveAnalyticsService(db_path=tmp_path / "flat.db").run_all()
    assert flat["forecast"].trend_direction == "Stable"
    assert flat["anomalies"].baseline_std == 0.0
    assert flat["anomalies"].anomalies_df.empty


def test_missing_recording_periods_never_treated_as_zero(tmp_path: Path) -> None:
    """Daily buckets must keep recorded 0-event days and omit unrecorded gap days."""
    _build_multi_session_db(
        tmp_path / "coverage.db",
        [
            ("2026-12-01T10:00:00Z", 60.0, [(1.0, "dog", 0.8)] * 3),
            ("2026-12-02T10:00:00Z", 60.0, []),  # Recorded zero-event day
            # 2026-12-03 intentionally has NO recording
            ("2026-12-04T10:00:00Z", 60.0, [(1.0, "dog", 0.8)] * 4),
            ("2026-12-05T10:00:00Z", 60.0, [(1.0, "dog", 0.8)] * 5),
        ],
    )
    svc = PredictiveAnalyticsService(db_path=tmp_path / "coverage.db")
    out = svc.run_all(granularity="time_bucket", freq="1D", horizon=2)
    fc = out["forecast"]
    assert fc.is_sufficient is True

    hist = fc.series_df[fc.series_df["series_type"] == "Historical"]
    labels = hist["label"].tolist()
    assert labels == ["2026-12-01", "2026-12-02", "2026-12-04", "2026-12-05"]
    assert "2026-12-03" not in labels
    day2 = hist[hist["label"] == "2026-12-02"].iloc[0]
    assert int(day2["event_count"]) == 0
    assert day2["coverage_status"] == "Recorded (0 events)"


def test_anomaly_detection_handles_zero_mad_and_flags_spikes(tmp_path: Path) -> None:
    """Test zero-MAD safety (>50% identical values) and genuine spike detection."""
    _build_multi_session_db(
        tmp_path / "spike.db",
        [
            ("2026-12-01T08:00:00Z", 60.0, [(1.0, "cow", 0.8)] * 2),
            ("2026-12-02T08:00:00Z", 60.0, [(1.0, "cow", 0.8)] * 2),
            ("2026-12-03T08:00:00Z", 60.0, [(1.0, "cow", 0.8)] * 2),
            ("2026-12-04T08:00:00Z", 60.0, [(1.0, "cow", 0.8)] * 2),
            ("2026-12-05T08:00:00Z", 60.0, [(1.0, "cow", 0.8)] * 2),
            ("2026-12-06T08:00:00Z", 60.0, [(1.0, "cow", 0.8)] * 14),  # Clear spike
        ],
    )
    svc = PredictiveAnalyticsService(db_path=tmp_path / "spike.db")
    anom = svc.run_all(z_threshold=1.8)["anomalies"]

    assert anom.is_sufficient is True
    assert anom.baseline_mad == 0.0
    assert len(anom.anomalies_df) == 1
    flagged = anom.anomalies_df.iloc[0]
    assert flagged["label"] == "S#6"
    assert flagged["anomaly_type"] == "High Spike"
    assert "exceeded baseline mean" in flagged["explanation"]

    with pytest.raises(ValueError):
        detect_anomalies(pd.DataFrame(), pd.DataFrame(), z_threshold=0.0)
    with pytest.raises(ValueError):
        forecast_activity(pd.DataFrame(), pd.DataFrame(), horizon=0)


def test_peak_time_block_handles_ties_and_unrecorded_blocks(tmp_path: Path) -> None:
    """Peak window handles ties and marks unrecorded blocks as No Recordings (not 0)."""
    _build_multi_session_db(
        tmp_path / "peak_tie.db",
        [
            ("2026-12-01T08:30:00Z", 60.0, [(1.0, "dog", 0.8)] * 4),  # Morning
            ("2026-12-01T20:30:00Z", 60.0, [(1.0, "cat", 0.8)] * 4),  # Evening
        ],
    )
    svc = PredictiveAnalyticsService(db_path=tmp_path / "peak_tie.db")
    peak = svc.run_all()["peak_window"]

    assert peak.is_sufficient is True
    assert peak.predicted_label == "Morning / Evening (Tie)"
    assert set(peak.unrecorded_blocks) == {"Afternoon", "Night"}

    afternoon_row = peak.block_summary_df[peak.block_summary_df["time_block"] == "Afternoon"].iloc[0]
    assert afternoon_row["coverage_status"] == "No Recordings"
    assert np.isnan(afternoon_row["observed_events"])


def test_phase7_charts_and_streamlit_apptest_both_scenarios(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Forecast & Anomalies tab renders cleanly on insufficient & sufficient DBs."""
    # 1. Production DB (currently insufficient data: 2 sessions, 3 events)
    monkeypatch.delenv("ANIMAL_MONITOR_DB_PATH", raising=False)
    at_prod = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at_prod.run()
    assert not at_prod.exception
    assert at_prod.tabs[4].label == "Forecast & Anomalies"
    assert any("Insufficient Historical Data" in m.value for m in at_prod.info)

    # 2. Sufficient multi-session temporary DB
    suff_db = tmp_path / "suff.db"
    _build_multi_session_db(
        suff_db,
        [
            ("2026-12-01T08:00:00Z", 60.0, [(1.0, "dog", 0.8)] * 2),
            ("2026-12-02T14:00:00Z", 60.0, [(1.0, "cat", 0.8)] * 3),
            ("2026-12-03T19:00:00Z", 60.0, [(1.0, "dog", 0.8)] * 4),
            ("2026-12-04T09:00:00Z", 60.0, [(1.0, "bird", 0.8)] * 5),
            ("2026-12-05T15:00:00Z", 60.0, [(1.0, "dog", 0.8)] * 12),
        ],
    )
    out = PredictiveAnalyticsService(db_path=suff_db).run_all(z_threshold=1.5)
    assert len(build_forecast_chart(out["forecast"].series_df, "Rate").data) >= 2
    assert len(build_anomaly_chart(out["anomalies"].observations_df, out["anomalies"].baseline_mean, "Rate").data) >= 2

    monkeypatch.setenv("ANIMAL_MONITOR_DB_PATH", str(suff_db))
    at_suff = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at_suff.run()
    assert not at_suff.exception
    assert not any("Insufficient Historical Data" in m.value for m in at_suff.info)
