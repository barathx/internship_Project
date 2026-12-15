"""Reusable Streamlit UI components and pure presentation helpers."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    """Render a styled dark monochrome KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_counting_rule_banner() -> None:
    """Render a visible explanation of the Phase 3 appearance-counting rule."""
    st.markdown(
        """
        <div class="rule-callout">
            <h4>How Animal Appearances Are Counted</h4>
            <ul>
                <li><strong>One count per zone entry:</strong> An appearance is recorded once when a tracked animal's bounding-box center enters a configured zone and persists for the confirmation window.</li>
                <li><strong>No repeated per-frame counting:</strong> Staying inside a zone across multiple frames does not add extra counts.</li>
                <li><strong>Leave &amp; re-enter:</strong> Leaving past the exit grace window and returning creates a new appearance event.</li>
                <li><strong>Tracking note:</strong> ByteTrack IDs are temporary association labels, not permanent proof of animal identity.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_most_observed_kpi(top_info: dict[str, Any]) -> tuple[str, str]:
    """Format the Most Observed Animal KPI value and subtitle, handling ties."""
    count = int(top_info.get("count", 0) or 0)
    tied = list(top_info.get("tied_classes") or [])
    share_pct = float(top_info.get("share_pct", 0.0) or 0.0)

    if count <= 0 or not tied:
        return "None", "No appearance events"
    if len(tied) > 1:
        names = " / ".join(c.capitalize() for c in tied)
        return f"{names} (Tie)", f"{count} appearances each ({share_pct:.1f}% share)"
    return tied[0].capitalize(), f"{count} appearances ({share_pct:.1f}% share)"


def format_busiest_time_block_kpi(time_blocks_df: pd.DataFrame) -> tuple[str, str]:
    """Format the Busiest Time Block KPI value and subtitle, handling ties."""
    if time_blocks_df.empty or int(time_blocks_df["count"].sum()) == 0:
        return "None", "No activity recorded"

    max_cnt = int(time_blocks_df["count"].max())
    top_rows = time_blocks_df[time_blocks_df["count"] == max_cnt]
    if len(top_rows) > 1:
        labels = " / ".join(top_rows["time_block"].astype(str).tolist())
        pct = float(top_rows.iloc[0]["percentage"])
        return f"{labels} (Tie)", f"{max_cnt} entries each ({pct:.1f}% share)"

    row = top_rows.iloc[0]
    return (
        str(row["time_block"]),
        f"{max_cnt} entries • {row['hour_range']} ({float(row['percentage']):.1f}%)",
    )


def format_busiest_zone_kpi(by_zone_df: pd.DataFrame) -> tuple[str, str]:
    """Format the Most Active Zone KPI value and subtitle, handling ties."""
    if by_zone_df.empty or int(by_zone_df["count"].sum()) == 0:
        return "None", "No zone entries recorded"

    max_cnt = int(by_zone_df["count"].max())
    top_rows = by_zone_df[by_zone_df["count"] == max_cnt]
    if len(top_rows) > 1:
        names = " / ".join(top_rows["zone_name"].astype(str).tolist())
        pct = float(top_rows.iloc[0]["percentage"])
        return f"{names} (Tie)", f"{max_cnt} entries each ({pct:.1f}% share)"

    row = top_rows.iloc[0]
    return (
        str(row["zone_name"]),
        f"{max_cnt} appearances ({float(row['percentage']):.1f}% share)",
    )


def resolve_annotated_video_for_session(
    source_file: str | None, outputs_dir: Path
) -> Path | None:
    """Locate the matching Phase 3/2 annotated video inside data/outputs/ for a session."""
    if not source_file or not outputs_dir.exists():
        return None

    # Handle both Windows and POSIX path separators stored in SQLite
    normalized = str(source_file).replace("\\", "/")
    stem = Path(normalized).stem
    if not stem:
        return None

    candidates = [
        outputs_dir / f"{stem}_counted.mp4",
        outputs_dir / f"{stem}_counted.avi",
        outputs_dir / f"{stem}_tracked.mp4",
        outputs_dir / f"{stem}_tracked.avi",
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def list_available_annotated_videos(outputs_dir: Path) -> list[Path]:
    """Return available Phase 3 counted and Phase 2 tracked videos in data/outputs/."""
    if not outputs_dir.exists():
        return []
    counted = sorted(outputs_dir.glob("*_counted.*"))
    tracked = sorted(outputs_dir.glob("*_tracked.*"))
    valid_exts = {".mp4", ".avi", ".mov", ".mkv"}
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in counted + tracked:
        if path.suffix.lower() in valid_exts and path.is_file() and path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered


def read_video_metadata(video_path: Path) -> dict[str, Any]:
    """Read frame count, FPS, resolution, and FourCC codec from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return {
            "readable": False,
            "frame_count": 0,
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "duration_s": 0.0,
            "fourcc": "",
        }

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    fourcc = "".join(chr((fc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
    cap.release()

    duration_s = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
    return {
        "readable": frame_count > 0 and width > 0 and height > 0,
        "frame_count": frame_count,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "duration_s": round(duration_s, 2),
        "fourcc": fourcc,
    }


def ensure_browser_playable_video(video_path: Path) -> tuple[Path, str]:
    """Return a browser-playable video path and MIME type for Streamlit st.video.

    If ``video_path`` is already encoded in browser-native H.264 or VP8/VP9, it
    is returned directly. Otherwise (e.g. OpenCV ``mp4v`` or ``XVID`` files),
    a cached H.264 MP4 preview is generated under ``.previews/``.
    """
    meta = read_video_metadata(video_path)
    fourcc_lower = str(meta.get("fourcc", "")).lower()
    if fourcc_lower in {"h264", "avc1", "x264"} and video_path.suffix.lower() == ".mp4":
        return video_path, "video/mp4"
    if fourcc_lower in {"vp80", "vp90"} and video_path.suffix.lower() == ".webm":
        return video_path, "video/webm"

    previews_dir = video_path.parent / ".previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    cached_h264 = previews_dir / f"{video_path.stem}_h264.mp4"

    src_mtime = video_path.stat().st_mtime
    if cached_h264.exists() and cached_h264.stat().st_size > 0 and cached_h264.stat().st_mtime >= src_mtime:
        return cached_h264, "video/mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return video_path, "video/mp4"

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    if fps <= 0.0:
        fps = 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    out_w = width + (width % 2)
    out_h = height + (height % 2)

    writer: cv2.VideoWriter | None = None
    if out_w > 0 and out_h > 0 and hasattr(cv2, "CAP_MSMF"):
        writer = cv2.VideoWriter(
            str(cached_h264),
            cv2.CAP_MSMF,
            cv2.VideoWriter_fourcc(*"H264"),
            fps,
            (out_w, out_h),
        )
        if not writer.isOpened():
            writer.release()
            writer = None

    if writer is None:
        cap.release()
        return video_path, "video/mp4"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.copyMakeBorder(
                    frame,
                    0,
                    out_h - frame.shape[0],
                    0,
                    out_w - frame.shape[1],
                    cv2.BORDER_CONSTANT,
                    value=(24, 24, 24),
                )
            writer.write(frame)
    finally:
        cap.release()
        writer.release()

    if cached_h264.exists() and cached_h264.stat().st_size > 0:
        return cached_h264, "video/mp4"
    return video_path, "video/mp4"


def match_session_to_video(video_path: Path, sessions_df: pd.DataFrame) -> pd.Series | None:
    """Find the most recent session row in sessions_df matching an annotated video."""
    if sessions_df.empty:
        return None
    stem = video_path.stem
    for suffix in ("_counted", "_tracked"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break

    for _, row in sessions_df.iterrows():
        src_stem = Path(str(row["source_file"]).replace("\\", "/")).stem
        if src_stem == stem:
            return row
    return None


def extract_video_frame(video_path: Path, frame_index: int) -> np.ndarray | None:
    """Decode a single 0-indexed frame from a video in RGB format for Streamlit preview."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            return None
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def prepare_review_table(
    events_df: pd.DataFrame,
    sort_by: str = "Confidence",
    ascending: bool = True,
) -> pd.DataFrame:
    """Format and sort events for Tab 4's Review table."""
    display_cols = [
        "Session ID",
        "Video Source",
        "Timestamp (s)",
        "Animal Class",
        "Track ID",
        "Zone",
        "Confidence",
    ]
    if events_df.empty:
        return pd.DataFrame(columns=display_cols)

    work = events_df.copy()
    sort_map = {
        "Confidence": ["confidence", "session_id", "ts_s"],
        "Animal Class": ["class", "confidence", "session_id"],
        "Session": ["session_id", "ts_s", "confidence"],
    }
    sort_cols = sort_map.get(sort_by, ["confidence", "session_id", "ts_s"])
    asc_flags = [ascending] + [True] * (len(sort_cols) - 1)
    work = work.sort_values(by=sort_cols, ascending=asc_flags)

    return pd.DataFrame(
        {
            "Session ID": work["session_id"].astype(int),
            "Video Source": work["source_file"].astype(str),
            "Timestamp (s)": work["ts_s"].round(3),
            "Animal Class": work["class"].astype(str).str.capitalize(),
            "Track ID": work["track_id"].astype(int),
            "Zone": work["zone_name"].astype(str),
            "Confidence": work["confidence"].round(4),
        }
    ).reset_index(drop=True)


def parse_zone_details_table(
    by_zone_df: pd.DataFrame, zones_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Combine zone appearance stats with geometry metadata parsed from polygon_json."""
    columns = ["Zone Name", "Appearances", "Share (%)", "Avg Confidence", "Coord Mode", "Vertices"]
    if by_zone_df.empty:
        return pd.DataFrame(columns=columns)

    meta_by_name: dict[str, tuple[str, int]] = {}
    if zones_df is not None and not zones_df.empty:
        for _, row in zones_df.iterrows():
            zname = str(row.get("name", ""))
            if zname in meta_by_name:
                continue
            coord_mode = "Unknown"
            vertices = 0
            try:
                payload = json.loads(str(row.get("polygon_json", "{}")))
                if isinstance(payload, dict):
                    coord_mode = "Normalized" if payload.get("normalized") else "Pixel"
                    poly = payload.get("polygon", [])
                    vertices = len(poly) if isinstance(poly, list) else 0
            except json.JSONDecodeError:
                pass
            meta_by_name[zname] = (coord_mode, vertices)

    rows = []
    for _, r in by_zone_df.iterrows():
        zname = str(r["zone_name"])
        coord_mode, vertices = meta_by_name.get(zname, ("Unknown", 0))
        rows.append(
            {
                "Zone Name": zname,
                "Appearances": int(r["count"]),
                "Share (%)": float(r["percentage"]),
                "Avg Confidence": float(r["avg_confidence"]),
                "Coord Mode": coord_mode,
                "Vertices": f"{vertices} points" if vertices > 0 else "N/A",
            }
        )
    return pd.DataFrame(rows)


def render_annotated_video_preview(
    sessions_df: pd.DataFrame,
    selected_session_id: int | None,
    outputs_dir: Path,
    session_events_df: pd.DataFrame,
    session_zones_df: pd.DataFrame,
    all_events_df: pd.DataFrame | None = None,
    all_zones_df: pd.DataFrame | None = None,
) -> None:
    """Render annotated video playback, frame scrubber, metadata, and zone counts."""
    st.subheader("Annotated Video Preview")

    available_videos = list_available_annotated_videos(outputs_dir)
    preferred_video: Path | None = None
    preferred_session_row: pd.Series | None = None

    if not sessions_df.empty:
        if selected_session_id is not None:
            sub = sessions_df[sessions_df["id"] == selected_session_id]
            if not sub.empty:
                preferred_session_row = sub.iloc[0]
                preferred_video = resolve_annotated_video_for_session(
                    str(preferred_session_row["source_file"]), outputs_dir
                )
        else:
            # Automatically choose the latest session that has an annotated video
            for _, row in sessions_df.iterrows():
                cand = resolve_annotated_video_for_session(str(row["source_file"]), outputs_dir)
                if cand is not None:
                    preferred_video = cand
                    preferred_session_row = row
                    break

    if not available_videos:
        st.info(
            "No annotated videos found in `data/outputs/`. "
            "Run `python -m src.zone_counter <video_path>` to generate an annotated video."
        )
        return

    default_index = available_videos.index(preferred_video) if preferred_video in available_videos else 0

    # Sync selectbox automatically whenever sidebar Session Scope changes
    if (
        "_overview_last_session_scope" not in st.session_state
        or st.session_state["_overview_last_session_scope"] != selected_session_id
    ):
        st.session_state["_overview_last_session_scope"] = selected_session_id
        st.session_state["overview_video_selector"] = available_videos[default_index]
    elif st.session_state.get("overview_video_selector") not in available_videos:
        st.session_state["overview_video_selector"] = available_videos[default_index]

    if selected_session_id is not None and preferred_session_row is not None and preferred_video is None:
        st.warning(
            f"Annotated video for Session #{selected_session_id} "
            f"(`{preferred_session_row['source_file']}`) was not found in `data/outputs/`. "
            "Showing another available video below."
        )

    chosen_video = st.selectbox(
        "Select Annotated Video",
        options=available_videos,
        format_func=lambda p: p.name,
        key="overview_video_selector",
    )

    # Always synchronize displayed metadata and zone counts to the actually chosen video
    if selected_session_id is not None and preferred_video == chosen_video:
        matched_session_row = preferred_session_row
    else:
        matched_session_row = match_session_to_video(chosen_video, sessions_df)

    meta = read_video_metadata(chosen_video)
    if not meta["readable"]:
        st.warning(f"Video `{chosen_video.name}` could not be decoded cleanly by OpenCV.")
        return

    playable_path, mime_type = ensure_browser_playable_video(chosen_video)

    col_video, col_meta = st.columns([1.8, 1.0], gap="large")

    with col_video:
        preview_mode = st.radio(
            "Preview Mode",
            options=["Video Player + Frame Scrubber", "Frame Scrubber Only"],
            horizontal=True,
            key="overview_video_preview_mode",
        )
        if preview_mode == "Video Player + Frame Scrubber":
            st.video(str(playable_path), format=mime_type)

        max_idx = max(0, meta["frame_count"] - 1)
        frame_num = st.slider(
            "Frame Scrubber (inspect bounding boxes, Track IDs, and zone overlays)",
            min_value=1,
            max_value=meta["frame_count"],
            value=1,
            key=f"scrubber_{chosen_video.name}_{selected_session_id}",
        )
        frame_rgb = extract_video_frame(chosen_video, min(max_idx, frame_num - 1))
        if frame_rgb is not None:
            st.image(
                frame_rgb,
                caption=f"{chosen_video.name} — Frame {frame_num}/{meta['frame_count']}",
                width="stretch",
            )

    with col_meta:
        st.markdown("**Session & Video Metadata**")
        if matched_session_row is not None:
            matched_sid = int(matched_session_row["id"])
            source_name = Path(str(matched_session_row["source_file"]).replace("\\", "/")).name
            st.write(f"- **Session ID:** `#{matched_sid}`")
            st.write(f"- **Source File:** `{source_name}`")
            st.write(f"- **Recorded At:** `{matched_session_row['recorded_at']}`")
            st.write(f"- **Model:** `{matched_session_row['model_version']}`")
        else:
            matched_sid = None
        st.write(f"- **Output File:** `{chosen_video.name}`")
        st.write(f"- **Resolution:** `{meta['width']} x {meta['height']}`")
        st.write(f"- **FPS / Frames:** `{meta['fps']} fps` • `{meta['frame_count']} frames`")
        st.write(f"- **Duration:** `{meta['duration_s']:.2f} s`")

        st.markdown("---")
        st.markdown("**Zone Count Summary (Video Session)**")
        ev_source = all_events_df if all_events_df is not None else session_events_df
        zn_source = all_zones_df if all_zones_df is not None else session_zones_df
        video_events = (
            ev_source[ev_source["session_id"] == matched_sid]
            if (matched_sid is not None and not ev_source.empty)
            else session_events_df
        )
        video_zones = (
            zn_source[zn_source["session_id"] == matched_sid]
            if (matched_sid is not None and not zn_source.empty)
            else session_zones_df
        )
        if video_zones.empty and video_events.empty:
            st.info("No zone data available for the selected video.")
        else:
            zone_names = list(
                dict.fromkeys(
                    (video_zones["name"].tolist() if not video_zones.empty else [])
                    + (video_events["zone_name"].tolist() if not video_events.empty else [])
                )
            )
            counts = (
                video_events["zone_name"].value_counts()
                if not video_events.empty
                else pd.Series(dtype=int)
            )
            summary_rows = [
                {"Zone": z, "Appearances": int(counts.get(z, 0))}
                for z in zone_names
            ]
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
