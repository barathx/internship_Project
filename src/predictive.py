"""Phase 7: Statistical activity forecasting and anomaly detection from SQLite history."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.analytics import (
    DEFAULT_TIME_BLOCKS,
    AnimalActivityAnalytics,
    _attach_event_timestamps,
    _clean_events_df,
    _resolve_time_block,
)
from src.config_loader import load_config

MIN_SESSIONS_OR_BUCKETS = 4
MIN_EVENTS_FOR_FORECAST = 8
EXPERIMENTAL_OBSERVATION_CUTOFF = 10
MIN_TIME_BLOCKS_FOR_PEAK = 2
MIN_OBSERVATIONS_FOR_ANOMALY = 6


@dataclass(frozen=True)
class ForecastResult:
    """Structured output for activity trend forecasting."""

    is_sufficient: bool
    reason: str
    reliability_label: str
    granularity: str
    trend_direction: str
    slope: float
    r_squared: float
    current_sessions: int
    current_events: int
    current_buckets: int
    required_sessions: int
    required_events: int
    required_buckets: int
    series_df: pd.DataFrame
    disclaimer: str


@dataclass(frozen=True)
class AnomalyResult:
    """Structured output for statistical anomaly detection."""

    is_sufficient: bool
    reason: str
    z_threshold: float
    baseline_mean: float
    baseline_std: float
    baseline_median: float
    baseline_mad: float
    observations_df: pd.DataFrame
    anomalies_df: pd.DataFrame
    reliability_label: str = "Insufficient Data"


@dataclass(frozen=True)
class PeakWindowEstimate:
    """Estimated peak daily time block derived strictly from recorded coverage."""

    is_sufficient: bool
    reason: str
    predicted_blocks: list[str]
    predicted_label: str
    expected_share_pct: float
    recorded_blocks_count: int
    unrecorded_blocks: list[str]
    block_summary_df: pd.DataFrame


def _get_default_z_threshold() -> float:
    """Read configured anomaly Z-score threshold from config.yaml."""
    try:
        cfg = load_config()
        val = float(cfg.get("analytics", {}).get("anomaly_z_threshold", 2.0))
        return val if val > 0 else 2.0
    except Exception:
        return 2.0


def _prepare_session_series(
    sessions_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build chronologically ordered per-session metrics preserving observed zeros.

    Every row in ``sessions_df`` represents an actual processed video recording,
    so a session with 0 matching events is a genuine observed zero (unlike
    unrecorded calendar gaps).
    """
    cols = [
        "step_index",
        "label",
        "recorded_time",
        "session_id",
        "duration_s",
        "value",
        "event_count",
        "coverage_status",
    ]
    if sessions_df is None or sessions_df.empty:
        return pd.DataFrame(columns=cols)

    s_work = sessions_df.copy()
    s_work["_rec_dt"] = pd.to_datetime(s_work["recorded_at"], errors="coerce", utc=True)
    s_work = s_work.dropna(subset=["_rec_dt"]).sort_values(by=["_rec_dt", "id"]).reset_index(drop=True)
    if s_work.empty:
        return pd.DataFrame(columns=cols)

    ev = _clean_events_df(events_df)
    ev_counts = (
        ev.groupby("session_id").size().to_dict()
        if not ev.empty and "session_id" in ev.columns
        else {}
    )

    rows: list[dict[str, Any]] = []
    for idx, srow in s_work.iterrows():
        sid = int(srow["id"])
        dur_s = float(srow.get("duration_s") or 0.0)
        cnt = int(ev_counts.get(sid, 0))
        rate = round(cnt / (dur_s / 60.0), 3) if dur_s > 0 else float(cnt)
        rows.append(
            {
                "step_index": idx + 1,
                "label": f"S#{sid}",
                "recorded_time": srow["_rec_dt"],
                "session_id": sid,
                "duration_s": round(dur_s, 3),
                "value": rate,
                "event_count": cnt,
                "coverage_status": "Recorded (0 events)" if cnt == 0 else "Recorded",
            }
        )
    return pd.DataFrame(rows)


def _prepare_recorded_bucket_series(
    sessions_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
    freq: str = "1h",
) -> pd.DataFrame:
    """Aggregate events across ONLY time buckets that have actual recording coverage.

    Buckets without any recorded session are intentionally excluded so missing
    recording periods are never misrepresented as zero animal activity.
    """
    cols = [
        "step_index",
        "label",
        "recorded_time",
        "recorded_sessions",
        "value",
        "event_count",
        "coverage_status",
    ]
    if sessions_df is None or sessions_df.empty:
        return pd.DataFrame(columns=cols)

    s_work = sessions_df.copy()
    s_work["_rec_dt"] = pd.to_datetime(s_work["recorded_at"], errors="coerce", utc=True)
    s_work = s_work.dropna(subset=["_rec_dt"])
    if s_work.empty:
        return pd.DataFrame(columns=cols)

    s_work["_bucket"] = s_work["_rec_dt"].dt.floor(freq)
    recorded_buckets = (
        s_work.groupby("_bucket", sort=True)
        .agg(recorded_sessions=("id", "nunique"))
        .reset_index()
    )

    ev = _attach_event_timestamps(events_df if events_df is not None else pd.DataFrame(), sessions_df=sessions_df)
    if not ev.empty:
        valid_ev = ev.dropna(subset=["event_time"]).copy()
        valid_ev["_bucket"] = valid_ev["event_time"].dt.floor(freq)
        ev_counts = valid_ev.groupby("_bucket").size().to_dict()
    else:
        ev_counts = {}

    rows: list[dict[str, Any]] = []
    for idx, brow in recorded_buckets.iterrows():
        bucket_dt = brow["_bucket"]
        cnt = int(ev_counts.get(bucket_dt, 0))
        fmt = "%Y-%m-%d" if freq.upper().endswith("D") else "%m-%d %H:%M"
        rows.append(
            {
                "step_index": idx + 1,
                "label": bucket_dt.strftime(fmt),
                "recorded_time": bucket_dt,
                "recorded_sessions": int(brow["recorded_sessions"]),
                "value": float(cnt),
                "event_count": cnt,
                "coverage_status": "Recorded (0 events)" if cnt == 0 else "Recorded",
            }
        )
    return pd.DataFrame(rows)


def forecast_activity(
    sessions_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
    *,
    granularity: str = "session",
    horizon: int = 3,
    freq: str = "1h",
    smoothing_alpha: float = 0.4,
    min_observations: int = MIN_SESSIONS_OR_BUCKETS,
    min_events: int = MIN_EVENTS_FOR_FORECAST,
) -> ForecastResult:
    """Generate short-horizon activity estimates from stored SQLite observations.

    When historical data is below minimum thresholds, ``is_sufficient`` is False
    and no forecast values are generated.
    """
    if horizon < 1 or horizon > 14:
        raise ValueError(f"Forecast horizon must be between 1 and 14, got {horizon}.")
    if not (0.0 < float(smoothing_alpha) <= 1.0):
        raise ValueError(f"smoothing_alpha must be in (0.0, 1.0], got {smoothing_alpha}.")

    if granularity == "session":
        hist_df = _prepare_session_series(sessions_df, events_df)
        unit_label = "sessions"
    elif granularity == "time_bucket":
        hist_df = _prepare_recorded_bucket_series(sessions_df, events_df, freq=freq)
        unit_label = "recorded time buckets"
    else:
        raise ValueError(f"Unsupported granularity '{granularity}'. Use 'session' or 'time_bucket'.")

    ev_clean = _clean_events_df(events_df)
    total_sessions = int(len(sessions_df)) if sessions_df is not None else 0
    total_events = int(len(ev_clean))
    total_buckets = int(len(hist_df))

    if total_buckets < min_observations or total_events < min_events:
        return ForecastResult(
            is_sufficient=False,
            reason=(
                f"Insufficient historical data: found {total_buckets} {unit_label} "
                f"(need >= {min_observations}) and {total_events} appearance events "
                f"(need >= {min_events})."
            ),
            reliability_label="Insufficient Data",
            granularity=granularity,
            trend_direction="Unavailable",
            slope=0.0,
            r_squared=0.0,
            current_sessions=total_sessions,
            current_events=total_events,
            current_buckets=total_buckets,
            required_sessions=min_observations,
            required_events=min_events,
            required_buckets=min_observations,
            series_df=pd.DataFrame(),
            disclaimer="Forecast suppressed because historical coverage is below minimum safeguards.",
        )

    y = hist_df["value"].to_numpy(dtype=float)
    x = np.arange(1, len(y) + 1, dtype=float)

    # 1. Linear trend fit
    reg = stats.linregress(x, y)
    slope = 0.0 if np.isnan(reg.slope) else float(reg.slope)
    intercept = float(np.mean(y)) if np.isnan(reg.intercept) else float(reg.intercept)
    r_squared = 0.0 if np.isnan(reg.rvalue) else float(reg.rvalue ** 2)

    fitted = intercept + slope * x
    residuals = y - fitted
    resid_std = float(np.std(residuals, ddof=1)) if len(y) > 2 else float(np.std(residuals))

    # 2. Simple exponential smoothing baseline to stabilize short-horizon level
    ses_level = float(y[0])
    for val in y[1:]:
        ses_level = smoothing_alpha * float(val) + (1.0 - smoothing_alpha) * ses_level

    scale_ref = max(1.0, float(np.mean(y)))
    if abs(slope) < 0.03 * scale_ref:
        trend_direction = "Stable"
    elif slope > 0:
        trend_direction = "Increasing"
    else:
        trend_direction = "Decreasing"

    if total_buckets < EXPERIMENTAL_OBSERVATION_CUTOFF:
        reliability_label = (
            f"Experimental Estimate (Minimum Data: {total_buckets} {unit_label})"
        )
    else:
        reliability_label = f"Statistical Estimate ({total_buckets} {unit_label})"

    # Combine historical observations and future estimates with explicit series_type
    hist_records = []
    for _, r in hist_df.iterrows():
        hist_records.append(
            {
                "step_index": int(r["step_index"]),
                "label": str(r["label"]),
                "series_type": "Historical",
                "value": round(float(r["value"]), 3),
                "lower_bound": np.nan,
                "upper_bound": np.nan,
                "event_count": int(r["event_count"]),
                "coverage_status": str(r["coverage_status"]),
            }
        )

    forecast_records = []
    last_step = int(x[-1])
    for step_offset in range(1, horizon + 1):
        fut_x = float(last_step + step_offset)
        trend_proj = intercept + slope * fut_x
        # Blend smoothed level with linear trend projection for robustness
        blended = max(0.0, 0.5 * ses_level + 0.5 * trend_proj)
        # Approximate uncertainty widens gently with horizon step
        spread = 1.96 * resid_std * np.sqrt(1.0 + (step_offset - 1) * 0.15)
        low = max(0.0, blended - spread)
        high = max(blended, blended + spread)

        fut_label = f"Est +{step_offset}"
        forecast_records.append(
            {
                "step_index": last_step + step_offset,
                "label": fut_label,
                "series_type": "Estimated Forecast",
                "value": round(float(blended), 3),
                "lower_bound": round(float(low), 3),
                "upper_bound": round(float(high), 3),
                "event_count": np.nan,
                "coverage_status": "Estimated (Future)",
            }
        )

    combined_df = pd.DataFrame(hist_records + forecast_records)
    return ForecastResult(
        is_sufficient=True,
        reason="Minimum historical observation safeguards met.",
        reliability_label=reliability_label,
        granularity=granularity,
        trend_direction=trend_direction,
        slope=round(slope, 4),
        r_squared=round(r_squared, 4),
        current_sessions=total_sessions,
        current_events=total_events,
        current_buckets=total_buckets,
        required_sessions=min_observations,
        required_events=min_events,
        required_buckets=min_observations,
        series_df=combined_df,
        disclaimer=(
            "Forecast values and approximate uncertainty ranges are statistical extrapolations "
            "from observed SQLite records, not guaranteed future counts."
        ),
    )


def detect_anomalies(
    sessions_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
    *,
    granularity: str = "session",
    freq: str = "1h",
    z_threshold: float | None = None,
    min_observations: int | None = None,
) -> AnomalyResult:
    """Detect statistically unusual activity spikes or drops using Z-score & MAD."""
    threshold = _get_default_z_threshold() if z_threshold is None else float(z_threshold)
    if threshold <= 0.0:
        raise ValueError(f"z_threshold must be > 0, got {threshold}.")

    # By Samuelson's inequality, sample Z-scores (ddof=1) are bounded by (n-1)/sqrt(n).
    # For standard threshold 2.0 (or >= 1.79), n=4 (max 1.50) and n=5 (max 1.79) cannot trigger.
    samuelson_default_min = (
        MIN_OBSERVATIONS_FOR_ANOMALY if threshold >= 1.79 else MIN_SESSIONS_OR_BUCKETS
    )
    effective_min_obs = (
        samuelson_default_min
        if min_observations is None
        else max(int(min_observations), samuelson_default_min)
    )

    if granularity == "session":
        obs_df = _prepare_session_series(sessions_df, events_df)
    elif granularity == "time_bucket":
        obs_df = _prepare_recorded_bucket_series(sessions_df, events_df, freq=freq)
    else:
        raise ValueError(f"Unsupported granularity '{granularity}'. Use 'session' or 'time_bucket'.")

    n_obs = len(obs_df)
    if n_obs < effective_min_obs:
        max_z_bound = ((n_obs - 1) / float(np.sqrt(n_obs))) if n_obs > 1 else 0.0
        math_note = (
            f" Mathematical limit (Samuelson's inequality): for n = {n_obs} observations, "
            f"sample Z-scores (ddof=1) cannot exceed (n-1)/sqrt(n) = {max_z_bound:.2f} < {threshold:.2f}."
            if n_obs >= 2 and max_z_bound < threshold
            else ""
        )
        return AnomalyResult(
            is_sufficient=False,
            reason=(
                f"Insufficient observations for anomaly detection: found {n_obs} "
                f"recorded intervals (need >= {effective_min_obs} for |z| >= {threshold:.2f}).{math_note}"
            ),
            z_threshold=threshold,
            baseline_mean=0.0,
            baseline_std=0.0,
            baseline_median=0.0,
            baseline_mad=0.0,
            observations_df=obs_df,
            anomalies_df=pd.DataFrame(),
            reliability_label="Insufficient Data",
        )

    reliability_label = (
        f"Experimental Anomaly Baseline ({n_obs} intervals; < {EXPERIMENTAL_OBSERVATION_CUTOFF} observations)"
        if n_obs < EXPERIMENTAL_OBSERVATION_CUTOFF
        else f"Statistical Anomaly Baseline ({n_obs} intervals)"
    )

    vals = obs_df["value"].to_numpy(dtype=float)
    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    median_val = float(np.median(vals))
    mad_val = float(np.median(np.abs(vals - median_val)))

    if std_val <= 1e-12:
        work = obs_df.copy()
        work["z_score"] = 0.0
        work["modified_z"] = 0.0
        work["is_anomaly"] = False
        work["anomaly_type"] = "Normal"
        work["explanation"] = "Zero variance across all recorded observations."
        return AnomalyResult(
            is_sufficient=True,
            reason="Zero variance across recorded intervals; no anomalies flagged.",
            z_threshold=threshold,
            baseline_mean=round(mean_val, 4),
            baseline_std=0.0,
            baseline_median=round(median_val, 4),
            baseline_mad=round(mad_val, 4),
            observations_df=work,
            anomalies_df=work.iloc[0:0].copy(),
            reliability_label=reliability_label,
        )

    z_scores = (vals - mean_val) / std_val
    if mad_val > 1e-12:
        mod_z_scores = 0.6745 * (vals - median_val) / mad_val
    else:
        # Safe fallback when >50% of values equal the median (MAD == 0)
        mod_z_scores = np.zeros_like(vals)

    work = obs_df.copy()
    work["z_score"] = np.round(z_scores, 3)
    work["modified_z"] = np.round(mod_z_scores, 3)

    anomaly_flags: list[bool] = []
    anomaly_types: list[str] = []
    explanations: list[str] = []

    for val, z in zip(vals, z_scores):
        if abs(z) >= threshold:
            anomaly_flags.append(True)
            if z > 0:
                anomaly_types.append("High Spike")
                explanations.append(
                    f"Observed {val:.2f} exceeded baseline mean {mean_val:.2f} "
                    f"(z = +{z:.2f} >= {threshold:.2f})."
                )
            else:
                anomaly_types.append("Unusual Drop")
                explanations.append(
                    f"Observed {val:.2f} fell below baseline mean {mean_val:.2f} "
                    f"(z = {z:.2f} <= -{threshold:.2f})."
                )
        else:
            anomaly_flags.append(False)
            anomaly_types.append("Normal")
            explanations.append(f"Within baseline range (z = {z:+.2f}).")

    work["is_anomaly"] = anomaly_flags
    work["anomaly_type"] = anomaly_types
    work["explanation"] = explanations

    flagged = work[work["is_anomaly"]].sort_values(
        by="z_score", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)

    return AnomalyResult(
        is_sufficient=True,
        reason="Anomaly detection completed using configured Z-score threshold.",
        z_threshold=threshold,
        baseline_mean=round(mean_val, 4),
        baseline_std=round(std_val, 4),
        baseline_median=round(median_val, 4),
        baseline_mad=round(mad_val, 4),
        observations_df=work,
        anomalies_df=flagged,
        reliability_label=reliability_label,
    )


def predict_peak_time_block(
    sessions_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
    *,
    time_blocks: dict[str, tuple[int, int]] | None = None,
    min_events: int = MIN_EVENTS_FOR_FORECAST,
    min_recorded_blocks: int = MIN_TIME_BLOCKS_FOR_PEAK,
) -> PeakWindowEstimate:
    """Estimate peak daily time block strictly from blocks with actual recordings."""
    blocks = time_blocks or DEFAULT_TIME_BLOCKS
    recorded_sessions_per_block: dict[str, int] = {lbl: 0 for lbl in blocks}
    event_counts_per_block: dict[str, int] = {lbl: 0 for lbl in blocks}

    if sessions_df is not None and not sessions_df.empty:
        s_dt = pd.to_datetime(sessions_df["recorded_at"], errors="coerce", utc=True).dropna()
        for dt in s_dt:
            lbl = _resolve_time_block(int(dt.hour), blocks)
            if lbl in recorded_sessions_per_block:
                recorded_sessions_per_block[lbl] += 1

    ev = _attach_event_timestamps(events_df if events_df is not None else pd.DataFrame(), sessions_df=sessions_df)
    if not ev.empty:
        valid_ev = ev.dropna(subset=["event_time"])
        for dt in valid_ev["event_time"]:
            lbl = _resolve_time_block(int(dt.hour), blocks)
            if lbl in event_counts_per_block:
                event_counts_per_block[lbl] += 1

    recorded_blocks = [lbl for lbl, scnt in recorded_sessions_per_block.items() if scnt > 0]
    unrecorded_blocks = [lbl for lbl, scnt in recorded_sessions_per_block.items() if scnt == 0]
    total_events = sum(event_counts_per_block.values())

    rows = []
    for lbl, (start_h, end_h) in blocks.items():
        scnt = recorded_sessions_per_block[lbl]
        ecnt = event_counts_per_block[lbl]
        rate_per_session = round(ecnt / scnt, 2) if scnt > 0 else np.nan
        share_pct = round((ecnt / total_events) * 100.0, 2) if (total_events > 0 and scnt > 0) else np.nan
        status = "Recorded" if scnt > 0 else "No Recordings"
        rows.append(
            {
                "time_block": lbl,
                "hour_range": f"{start_h:02d}:00-{end_h:02d}:00",
                "recorded_sessions": scnt,
                "observed_events": ecnt if scnt > 0 else np.nan,
                "events_per_session": rate_per_session,
                "share_pct": share_pct,
                "coverage_status": status,
            }
        )
    summary_df = pd.DataFrame(rows)

    if len(recorded_blocks) < min_recorded_blocks or total_events < min_events:
        return PeakWindowEstimate(
            is_sufficient=False,
            reason=(
                f"Need recordings across >= {min_recorded_blocks} time blocks and >= {min_events} "
                f"events (currently {len(recorded_blocks)} recorded block(s), {total_events} events)."
            ),
            predicted_blocks=[],
            predicted_label="Insufficient Data",
            expected_share_pct=0.0,
            recorded_blocks_count=len(recorded_blocks),
            unrecorded_blocks=unrecorded_blocks,
            block_summary_df=summary_df,
        )

    recorded_df = summary_df[summary_df["recorded_sessions"] > 0]
    max_rate = float(recorded_df["events_per_session"].max())
    top_rows = recorded_df[recorded_df["events_per_session"] == max_rate]
    top_blocks = top_rows["time_block"].astype(str).tolist()
    label = " / ".join(top_blocks) + (" (Tie)" if len(top_blocks) > 1 else "")
    top_share = float(top_rows.iloc[0]["share_pct"])

    return PeakWindowEstimate(
        is_sufficient=True,
        reason="Peak window estimated from recorded time blocks (by events per recorded session).",
        predicted_blocks=top_blocks,
        predicted_label=label,
        expected_share_pct=top_share,
        recorded_blocks_count=len(recorded_blocks),
        unrecorded_blocks=unrecorded_blocks,
        block_summary_df=summary_df,
    )


class PredictiveAnalyticsService:
    """High-level Phase 7 service querying SQLite via AnimalActivityAnalytics."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.analytics = AnimalActivityAnalytics(db_path=db_path)

    def run_all(
        self,
        *,
        session_id: int | None = None,
        animal_class: str | None = None,
        zone: int | str | None = None,
        granularity: str = "session",
        horizon: int = 3,
        freq: str = "1h",
        z_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Load stored SQLite history and run forecasting, anomaly, and peak analyses."""
        sessions_df, _, events_df = self.analytics.load_data(
            session_id=session_id,
            animal_class=animal_class,
            zone=zone,
        )
        if session_id is not None and not sessions_df.empty:
            sessions_scope = sessions_df[sessions_df["id"] == session_id]
        else:
            sessions_scope = sessions_df

        return {
            "forecast": forecast_activity(
                sessions_scope,
                events_df,
                granularity=granularity,
                horizon=horizon,
                freq=freq,
            ),
            "anomalies": detect_anomalies(
                sessions_scope,
                events_df,
                granularity=granularity,
                freq=freq,
                z_threshold=z_threshold,
            ),
            "peak_window": predict_peak_time_block(sessions_scope, events_df),
        }


def main() -> int:
    """CLI entrypoint for inspecting Phase 7 predictive analytics."""
    parser = argparse.ArgumentParser(
        description="Run Phase 7 forecasting and anomaly checks on SQLite records."
    )
    parser.add_argument("--db", default=None, help="Optional SQLite DB path override.")
    parser.add_argument("--granularity", choices=["session", "time_bucket"], default="session")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--z-threshold", type=float, default=None)
    args = parser.parse_args()

    service = PredictiveAnalyticsService(db_path=args.db)
    out = service.run_all(
        granularity=args.granularity,
        horizon=args.horizon,
        z_threshold=args.z_threshold,
    )
    fc: ForecastResult = out["forecast"]
    an: AnomalyResult = out["anomalies"]
    pk: PeakWindowEstimate = out["peak_window"]

    print("=" * 70)
    print("PHASE 7: PREDICTIVE ANALYTICS & ANOMALY DETECTION")
    print("=" * 70)
    print(f"Forecast Sufficient : {fc.is_sufficient} ({fc.reliability_label})")
    print(f"Forecast Reason     : {fc.reason}")
    if fc.is_sufficient:
        print(f"Trend Direction     : {fc.trend_direction} (slope={fc.slope}, R^2={fc.r_squared})")
        print(fc.series_df.to_string(index=False))
    print(f"\nAnomaly Sufficient  : {an.is_sufficient} (z_threshold={an.z_threshold})")
    print(f"Anomaly Reason      : {an.reason}")
    if an.is_sufficient:
        print(f"Flagged Anomalies   : {len(an.anomalies_df)}")
    print(f"\nPeak Estimate       : {pk.predicted_label} | {pk.reason}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
