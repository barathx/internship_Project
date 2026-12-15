"""Phase 5: Statistical analytics for animal appearances stored in SQLite."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import load_config
from src.database import AnimalMonitoringDB

DEFAULT_TARGET_CLASSES = ["bird", "cat", "dog", "horse", "cow"]

# Configurable daily time blocks: (start_hour_inclusive, end_hour_exclusive)
DEFAULT_TIME_BLOCKS: dict[str, tuple[int, int]] = {
    "Morning": (6, 12),
    "Afternoon": (12, 18),
    "Evening": (18, 24),
    "Night": (0, 6),
}

DEFAULT_CONFIDENCE_BINS = [0.0, 0.4, 0.6, 0.8, 1.0]


def _get_configured_target_classes() -> list[str]:
    """Read target animal class names from config.yaml with safe fallback."""
    try:
        cfg = load_config()
        classes = list(cfg.get("target_classes", {}).keys())
        return [str(c).lower() for c in classes] if classes else list(DEFAULT_TARGET_CLASSES)
    except Exception:
        return list(DEFAULT_TARGET_CLASSES)


def _clean_events_df(events_df: pd.DataFrame | None) -> pd.DataFrame:
    """Return a validated copy of events_df with clean numeric/string types."""
    if events_df is None or events_df.empty:
        return pd.DataFrame(
            columns=[
                "id",
                "session_id",
                "source_file",
                "ts_s",
                "class",
                "track_id",
                "zone_id",
                "zone_name",
                "confidence",
                "recorded_at",
                "event_time",
            ]
        )

    df = events_df.copy()
    if "class" in df.columns:
        df["class"] = df["class"].astype(str).str.strip().str.lower()
        df = df[~df["class"].isin({"", "none", "nan"})]
    if "ts_s" in df.columns:
        df["ts_s"] = pd.to_numeric(df["ts_s"], errors="coerce")
    if "confidence" in df.columns:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    return df


def _attach_event_timestamps(
    events_df: pd.DataFrame, sessions_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Compute wall-clock `event_time` from session `recorded_at` + event `ts_s`."""
    df = _clean_events_df(events_df)
    if df.empty:
        df["event_time"] = pd.Series(dtype="datetime64[ns, UTC]")
        return df

    if "recorded_at" not in df.columns and sessions_df is not None and not sessions_df.empty:
        sess_cols = sessions_df[["id", "recorded_at"]].rename(columns={"id": "session_id"})
        df = df.merge(sess_cols, on="session_id", how="left")

    if "recorded_at" in df.columns:
        base_time = pd.to_datetime(df["recorded_at"], errors="coerce", utc=True)
        offsets = pd.to_timedelta(df["ts_s"].fillna(0.0), unit="s")
        df["event_time"] = base_time + offsets
    elif "event_time" in df.columns:
        df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce", utc=True)
    else:
        df["event_time"] = pd.NaT

    return df


def total_appearances(events_df: pd.DataFrame | None) -> int:
    """1. Calculate total number of stored animal appearance events."""
    df = _clean_events_df(events_df)
    return int(len(df))


def appearances_by_class(
    events_df: pd.DataFrame | None,
    target_classes: list[str] | None = None,
    include_zero_classes: bool = True,
) -> pd.DataFrame:
    """2. Count animal appearances per class with percentage shares."""
    df = _clean_events_df(events_df)
    classes = [c.lower() for c in target_classes] if target_classes else _get_configured_target_classes()

    counts = df["class"].value_counts() if not df.empty and "class" in df.columns else pd.Series(dtype=int)
    observed_classes = list(counts.index)

    all_classes = list(dict.fromkeys(classes + observed_classes)) if include_zero_classes else observed_classes
    if not all_classes:
        return pd.DataFrame(columns=["animal_class", "count", "percentage"])

    total = float(counts.sum()) if len(counts) > 0 else 0.0
    rows = []
    for cls_name in all_classes:
        cnt = int(counts.get(cls_name, 0))
        pct = round((cnt / total) * 100.0, 2) if total > 0 else 0.0
        rows.append({"animal_class": cls_name, "count": cnt, "percentage": pct})

    result = pd.DataFrame(rows)
    return result.sort_values(by=["count", "animal_class"], ascending=[False, True]).reset_index(drop=True)


def most_frequent_animal(events_df: pd.DataFrame | None) -> dict[str, Any]:
    """3. Identify the most frequently observed animal class (handling ties & empty data)."""
    class_df = appearances_by_class(events_df, include_zero_classes=False)
    if class_df.empty or int(class_df["count"].max()) == 0:
        return {
            "animal_class": None,
            "count": 0,
            "share_pct": 0.0,
            "tied_classes": [],
        }

    top_count = int(class_df["count"].max())
    top_rows = class_df[class_df["count"] == top_count]
    tied_classes = sorted(top_rows["animal_class"].tolist())
    top_row = top_rows.iloc[0]

    return {
        "animal_class": str(top_row["animal_class"]),
        "count": top_count,
        "share_pct": float(top_row["percentage"]),
        "tied_classes": tied_classes,
    }


def activity_timeline(
    events_df: pd.DataFrame | None,
    mode: str = "wall_clock",
    freq: str = "1min",
    bin_seconds: float = 1.0,
) -> pd.DataFrame:
    """4. Build an animal activity timeline binned by wall-clock time or video seconds.

    Args:
        events_df: Events DataFrame (with ``event_time``/``recorded_at`` and ``ts_s``).
        mode: ``"wall_clock"`` bins by ``event_time`` using ``freq`` (e.g. ``"1min"``,
            ``"1h"``); ``"video_seconds"`` bins relative ``ts_s`` by ``bin_seconds``.
        freq: Pandas floor frequency string for ``wall_clock`` mode.
        bin_seconds: Bin width in seconds for ``video_seconds`` mode.
    """
    df = _attach_event_timestamps(events_df)
    if df.empty:
        return pd.DataFrame(columns=["time_bucket", "count", "classes"])

    if mode == "video_seconds":
        valid = df.dropna(subset=["ts_s"]).copy()
        if valid.empty:
            return pd.DataFrame(columns=["time_bucket", "count", "classes"])
        width = max(0.1, float(bin_seconds))
        valid["time_bucket"] = np.floor(valid["ts_s"].to_numpy() / width) * width
    elif mode == "wall_clock":
        valid = df.dropna(subset=["event_time"]).copy()
        if valid.empty:
            return pd.DataFrame(columns=["time_bucket", "count", "classes"])
        valid["time_bucket"] = valid["event_time"].dt.floor(freq)
    else:
        raise ValueError(f"Unsupported timeline mode '{mode}'. Use 'wall_clock' or 'video_seconds'.")

    grouped = (
        valid.groupby("time_bucket", sort=True)
        .agg(
            count=("class", "size"),
            classes=("class", lambda s: ", ".join(sorted(set(s)))),
        )
        .reset_index()
    )
    return grouped


def _resolve_time_block(hour: int, time_blocks: dict[str, tuple[int, int]]) -> str:
    """Map an hour [0..23] to its configured time-block label."""
    for label, (start_h, end_h) in time_blocks.items():
        if start_h <= end_h:
            if start_h <= hour < end_h:
                return label
        else:
            # Supports wrap-around blocks if user customizes e.g. (22, 6)
            if hour >= start_h or hour < end_h:
                return label
    return "Other"


def activity_by_time_block(
    events_df: pd.DataFrame | None,
    time_blocks: dict[str, tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """5. Aggregate activity counts across Morning, Afternoon, Evening, and Night."""
    blocks = time_blocks or DEFAULT_TIME_BLOCKS
    df = _attach_event_timestamps(events_df)

    counts_map: dict[str, int] = {label: 0 for label in blocks}
    if not df.empty:
        valid = df.dropna(subset=["event_time"]).copy()
        if not valid.empty:
            hours = valid["event_time"].dt.hour.astype(int)
            assigned = hours.map(lambda h: _resolve_time_block(h, blocks))
            vc = assigned.value_counts()
            for label in blocks:
                counts_map[label] = int(vc.get(label, 0))

    total = float(sum(counts_map.values()))
    rows = []
    for label, (start_h, end_h) in blocks.items():
        cnt = counts_map[label]
        pct = round((cnt / total) * 100.0, 2) if total > 0 else 0.0
        rows.append(
            {
                "time_block": label,
                "hour_range": f"{start_h:02d}:00-{end_h:02d}:00",
                "count": cnt,
                "percentage": pct,
            }
        )
    return pd.DataFrame(rows)


def appearances_by_zone(
    events_df: pd.DataFrame | None,
    zones_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """6. Compute zone-wise appearance counts, percentages, and mean confidence."""
    df = _clean_events_df(events_df)

    all_zone_names: list[str] = []
    if zones_df is not None and not zones_df.empty and "name" in zones_df.columns:
        all_zone_names = list(dict.fromkeys(zones_df["name"].dropna().astype(str).tolist()))

    if df.empty or "zone_name" not in df.columns:
        if not all_zone_names:
            return pd.DataFrame(columns=["zone_name", "count", "percentage", "avg_confidence"])
        return pd.DataFrame(
            [
                {
                    "zone_name": name,
                    "count": 0,
                    "percentage": 0.0,
                    "avg_confidence": 0.0,
                }
                for name in all_zone_names
            ]
        )

    valid_conf = df["confidence"].where((df["confidence"] >= 0.0) & (df["confidence"] <= 1.0))
    work = df.assign(_valid_conf=valid_conf)

    grouped = (
        work.groupby("zone_name", as_index=False)
        .agg(
            count=("id", "size") if "id" in work.columns else ("zone_name", "size"),
            avg_confidence=("_valid_conf", "mean"),
        )
    )
    grouped["avg_confidence"] = grouped["avg_confidence"].fillna(0.0).round(4)

    # Ensure zero-event zones from zones_df are still represented
    existing = set(grouped["zone_name"].tolist())
    extra_rows = [
        {"zone_name": name, "count": 0, "avg_confidence": 0.0}
        for name in all_zone_names
        if name not in existing
    ]
    if extra_rows:
        grouped = pd.concat([grouped, pd.DataFrame(extra_rows)], ignore_index=True)

    total = float(grouped["count"].sum())
    grouped["percentage"] = np.where(
        total > 0, np.round((grouped["count"] / total) * 100.0, 2), 0.0
    )
    grouped = grouped[["zone_name", "count", "percentage", "avg_confidence"]]
    return grouped.sort_values(by=["count", "zone_name"], ascending=[False, True]).reset_index(drop=True)


def _extract_valid_confidences(events_df: pd.DataFrame | None) -> np.ndarray:
    """Extract valid numeric confidence values in [0.0, 1.0] as a 1D NumPy array."""
    df = _clean_events_df(events_df)
    if df.empty or "confidence" not in df.columns:
        return np.array([], dtype=float)
    vals = df["confidence"].dropna().to_numpy(dtype=float)
    return vals[(vals >= 0.0) & (vals <= 1.0)]


def average_confidence(events_df: pd.DataFrame | None) -> float:
    """7. Calculate the mean detection confidence across valid appearance events."""
    vals = _extract_valid_confidences(events_df)
    if vals.size == 0:
        return 0.0
    return round(float(np.mean(vals)), 4)


def confidence_summary_stats(events_df: pd.DataFrame | None) -> dict[str, float]:
    """Compute min, max, mean, median, and std confidence summary using NumPy."""
    vals = _extract_valid_confidences(events_df)
    if vals.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "std": 0.0}
    return {
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
        "median": round(float(np.median(vals)), 4),
        "std": round(float(np.std(vals)), 4),
    }


def confidence_distribution(
    events_df: pd.DataFrame | None,
    bins: list[float] | None = None,
) -> pd.DataFrame:
    """8. Compute confidence score distribution across intervals using NumPy histogram."""
    edges = bins or DEFAULT_CONFIDENCE_BINS
    if len(edges) < 2:
        raise ValueError("Confidence bins must contain at least two boundary edges.")

    vals = _extract_valid_confidences(events_df)
    counts, hist_edges = np.histogram(vals, bins=edges)
    total = float(counts.sum())

    rows = []
    for i in range(len(counts)):
        low, high = float(hist_edges[i]), float(hist_edges[i + 1])
        cnt = int(counts[i])
        pct = round((cnt / total) * 100.0, 2) if total > 0 else 0.0
        rows.append(
            {
                "confidence_range": f"{low:.2f}-{high:.2f}",
                "count": cnt,
                "percentage": pct,
            }
        )
    return pd.DataFrame(rows)


def low_confidence_events(
    events_df: pd.DataFrame | None,
    threshold: float = 0.60,
) -> pd.DataFrame:
    """9. Identify stored appearance events with confidence strictly below threshold."""
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"Confidence threshold must be between 0.0 and 1.0, got {threshold}.")

    df = _clean_events_df(events_df)
    if df.empty or "confidence" not in df.columns:
        return df.iloc[0:0].copy()

    mask = (df["confidence"] >= 0.0) & (df["confidence"] < float(threshold))
    filtered = df[mask].sort_values(by=["confidence", "ts_s"], ascending=[True, True])
    return filtered.reset_index(drop=True)


def compare_sessions(
    sessions_df: pd.DataFrame | None,
    events_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """10. Compare activity counts, dominant classes, and confidence across sessions."""
    columns = [
        "session_id",
        "source_file",
        "recorded_at",
        "duration_s",
        "total_appearances",
        "unique_classes",
        "most_frequent_class",
        "avg_confidence",
        "appearances_per_min",
    ]
    if sessions_df is None or sessions_df.empty:
        return pd.DataFrame(columns=columns)

    ev = _clean_events_df(events_df)
    rows: list[dict[str, Any]] = []

    for _, srow in sessions_df.iterrows():
        sid = int(srow["id"])
        duration_s = float(srow.get("duration_s") or 0.0)
        sub_ev = ev[ev["session_id"] == sid] if not ev.empty and "session_id" in ev.columns else ev.iloc[0:0]

        tot = total_appearances(sub_ev)
        uniq = int(sub_ev["class"].nunique()) if not sub_ev.empty else 0
        top_info = most_frequent_animal(sub_ev)
        avg_conf = average_confidence(sub_ev)
        rate_per_min = round((tot / (duration_s / 60.0)), 2) if duration_s > 0 else 0.0

        rows.append(
            {
                "session_id": sid,
                "source_file": str(srow.get("source_file", "")),
                "recorded_at": str(srow.get("recorded_at", "")),
                "duration_s": round(duration_s, 3),
                "total_appearances": tot,
                "unique_classes": uniq,
                "most_frequent_class": top_info["animal_class"],
                "avg_confidence": avg_conf,
                "appearances_per_min": rate_per_min,
            }
        )

    result = pd.DataFrame(rows)
    return result.sort_values(by="session_id", ascending=False).reset_index(drop=True)


class AnimalActivityAnalytics:
    """High-level analytics service loading Phase 3 appearance events from SQLite."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db = AnimalMonitoringDB(db_path=db_path)

    def load_data(
        self,
        session_id: int | None = None,
        animal_class: str | None = None,
        zone: int | str | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Fetch sessions, zones, and timestamp-enriched appearance events from SQLite."""
        sessions_df = self.db.get_sessions()
        zones_df = self.db.get_zones(session_id=session_id)
        events_df = self.db.get_events(
            session_id=session_id,
            animal_class=animal_class,
            zone=zone,
        )
        enriched_events = _attach_event_timestamps(events_df, sessions_df=sessions_df)
        return sessions_df, zones_df, enriched_events

    def generate_summary_report(
        self,
        session_id: int | None = None,
        low_conf_threshold: float = 0.60,
    ) -> dict[str, Any]:
        """Compute all Phase 5 analytics metrics from the SQLite database."""
        sessions_df, zones_df, events_df = self.load_data(session_id=session_id)
        if session_id is not None and not sessions_df.empty:
            sessions_view = sessions_df[sessions_df["id"] == session_id]
        else:
            sessions_view = sessions_df

        return {
            "total_appearances": total_appearances(events_df),
            "by_class": appearances_by_class(events_df),
            "most_frequent_animal": most_frequent_animal(events_df),
            "timeline": activity_timeline(events_df, mode="wall_clock", freq="1min"),
            "time_blocks": activity_by_time_block(events_df),
            "by_zone": appearances_by_zone(events_df, zones_df=zones_df),
            "average_confidence": average_confidence(events_df),
            "confidence_stats": confidence_summary_stats(events_df),
            "confidence_distribution": confidence_distribution(events_df),
            "low_confidence_events": low_confidence_events(events_df, threshold=low_conf_threshold),
            "session_comparison": compare_sessions(sessions_view, events_df),
        }


def format_analytics_report(report: dict[str, Any], low_conf_threshold: float) -> str:
    """Format the full Phase 5 analytics summary for readable terminal output."""
    top = report["most_frequent_animal"]
    top_str = (
        f"{top['animal_class']} (count={top['count']}, share={top['share_pct']}%)"
        if top["animal_class"]
        else "None (no events)"
    )

    lines = [
        "=" * 70,
        "PHASE 5: ANIMAL ACTIVITY ANALYTICS REPORT",
        "=" * 70,
        f"Total Appearances     : {report['total_appearances']}",
        f"Most Frequent Animal  : {top_str}",
        f"Average Confidence    : {report['average_confidence']:.4f}",
        f"Confidence Stats      : {report['confidence_stats']}",
        "",
        "--- Appearances by Class ---",
        report["by_class"].to_string(index=False) if not report["by_class"].empty else "No data",
        "",
        "--- Activity by Time Block ---",
        report["time_blocks"].to_string(index=False) if not report["time_blocks"].empty else "No data",
        "",
        "--- Appearances by Zone ---",
        report["by_zone"].to_string(index=False) if not report["by_zone"].empty else "No data",
        "",
        "--- Confidence Distribution ---",
        report["confidence_distribution"].to_string(index=False),
        "",
        f"--- Low-Confidence Events (< {low_conf_threshold:.2f}) ---",
        (
            report["low_confidence_events"][
                ["id", "session_id", "ts_s", "class", "track_id", "zone_name", "confidence"]
            ].to_string(index=False)
            if not report["low_confidence_events"].empty
            else "None"
        ),
        "",
        "--- Session-Wise Comparison ---",
        (
            report["session_comparison"].to_string(index=False)
            if not report["session_comparison"].empty
            else "No sessions recorded"
        ),
        "=" * 70,
    ]
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 5 analytics report generation."""
    parser = argparse.ArgumentParser(
        description="Run Phase 5 statistical analytics on stored SQLite appearance events."
    )
    parser.add_argument("--db", default=None, help="Optional SQLite DB path override.")
    parser.add_argument("--session-id", type=int, default=None, help="Optional session ID filter.")
    parser.add_argument(
        "--low-conf-threshold",
        type=float,
        default=0.60,
        help="Confidence cutoff for flagging low-confidence events (default: 0.60).",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint for Phase 5 analytics."""
    args = _parse_args()
    try:
        analytics = AnimalActivityAnalytics(db_path=args.db)
        report = analytics.generate_summary_report(
            session_id=args.session_id,
            low_conf_threshold=args.low_conf_threshold,
        )
        print(format_analytics_report(report, args.low_conf_threshold))
        return 0
    except Exception as exc:
        print(f"[ERROR] Analytics failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
