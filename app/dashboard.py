"""Phase 6: Professional Streamlit dashboard for Animal Detection & Activity Monitoring."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app/dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui.charts import (  # noqa: E402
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
)
from app.ui.components import (  # noqa: E402
    format_busiest_time_block_kpi,
    format_busiest_zone_kpi,
    format_most_observed_kpi,
    parse_zone_details_table,
    prepare_review_table,
    render_annotated_video_preview,
    render_counting_rule_banner,
    render_kpi_card,
)
from app.ui.theme import PLOTLY_CONFIG, apply_dark_monochrome_theme  # noqa: E402
from src.analytics import (  # noqa: E402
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
from src.config_loader import load_config, resolve_project_path  # noqa: E402
from src.predictive import (  # noqa: E402
    _get_default_z_threshold,
    detect_anomalies,
    forecast_activity,
    predict_peak_time_block,
)


@st.cache_data(ttl=30)
def _load_sqlite_snapshot(
    db_path_str: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Load sessions, zones, and enriched events from SQLite with short caching."""
    analytics = AnimalActivityAnalytics(db_path=db_path_str)
    sessions_df, zones_df, events_df = analytics.load_data()
    return sessions_df, zones_df, events_df, str(analytics.db.db_path)


def _get_outputs_dir() -> Path:
    """Resolve data/outputs directory from config.yaml with safe fallback."""
    try:
        cfg = load_config()
        return resolve_project_path(cfg["paths"]["outputs_dir"])
    except Exception:
        return PROJECT_ROOT / "data" / "outputs"


def _get_target_classes() -> list[str]:
    """Read configured animal class names from config.yaml."""
    try:
        cfg = load_config()
        return [str(c).lower() for c in cfg.get("target_classes", {}).keys()]
    except Exception:
        return ["bird", "cat", "dog", "horse", "cow"]


def _apply_scope_filters(
    events_df: pd.DataFrame,
    zones_df: pd.DataFrame,
    *,
    session_id: int | None,
    selected_classes: list[str],
    selected_zones: list[str],
    min_confidence: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter events and zones cleanly according to active dashboard controls."""
    scoped_zones = zones_df.copy()
    if session_id is not None and not scoped_zones.empty:
        scoped_zones = scoped_zones[scoped_zones["session_id"] == session_id]
    if selected_zones and not scoped_zones.empty:
        scoped_zones = scoped_zones[scoped_zones["name"].isin(selected_zones)]

    if events_df.empty:
        return events_df.copy(), scoped_zones

    scoped_events = events_df.copy()
    if session_id is not None:
        scoped_events = scoped_events[scoped_events["session_id"] == session_id]
    if selected_classes:
        scoped_events = scoped_events[scoped_events["class"].isin(selected_classes)]
    else:
        scoped_events = scoped_events.iloc[0:0]
    if selected_zones:
        scoped_events = scoped_events[scoped_events["zone_name"].isin(selected_zones)]
    else:
        scoped_events = scoped_events.iloc[0:0]
    if min_confidence is not None and min_confidence > 0.0 and not scoped_events.empty:
        scoped_events = scoped_events[scoped_events["confidence"] >= float(min_confidence)]

    return scoped_events.reset_index(drop=True), scoped_zones.reset_index(drop=True)


def _render_overview_tab(
    filtered_events: pd.DataFrame,
    scoped_zones: pd.DataFrame,
    sessions_df: pd.DataFrame,
    selected_session_id: int | None,
    target_classes: list[str],
    outputs_dir: Path,
    all_events_df: pd.DataFrame | None = None,
    all_zones_df: pd.DataFrame | None = None,
) -> None:
    """Render Tab 1: Overview."""
    tot_count = total_appearances(filtered_events)
    top_info = most_frequent_animal(filtered_events)
    top_value, top_sub = format_most_observed_kpi(top_info)

    time_blocks_df = activity_by_time_block(filtered_events)
    busiest_val, busiest_sub = format_busiest_time_block_kpi(time_blocks_df)

    avg_conf = average_confidence(filtered_events)
    conf_stats = confidence_summary_stats(filtered_events)
    conf_val = f"{avg_conf * 100:.1f}%" if tot_count > 0 else "0.0%"
    conf_sub = (
        f"Range: {conf_stats['min']:.2f} - {conf_stats['max']:.2f} (Mean {avg_conf:.3f})"
        if tot_count > 0
        else "No detections in current filter"
    )

    session_count = 1 if selected_session_id is not None else len(sessions_df)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Animal Appearances",
            str(tot_count),
            f"Across {session_count} session(s)",
        )
    with k2:
        render_kpi_card("Most Observed Animal", top_value, top_sub)
    with k3:
        render_kpi_card("Busiest Time Block", busiest_val, busiest_sub)
    with k4:
        render_kpi_card("Average Confidence", conf_val, conf_sub)

    render_counting_rule_banner()

    if tot_count == 0:
        st.info("No appearance events match the current filter selection.")
    else:
        by_class_df = appearances_by_class(filtered_events, target_classes=target_classes)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.plotly_chart(build_class_bar_chart(by_class_df), width="stretch", config=PLOTLY_CONFIG)
        with c2:
            st.plotly_chart(
                build_class_donut_chart(by_class_df, total_count=tot_count),
                width="stretch",
                config=PLOTLY_CONFIG,
            )

    st.markdown("---")
    render_annotated_video_preview(
        sessions_df=sessions_df,
        selected_session_id=selected_session_id,
        outputs_dir=outputs_dir,
        session_events_df=filtered_events,
        session_zones_df=scoped_zones,
        all_events_df=all_events_df,
        all_zones_df=all_zones_df,
    )


def _render_timeline_tab(
    filtered_events: pd.DataFrame,
    sessions_df: pd.DataFrame,
    selected_session_id: int | None,
    selected_classes: list[str],
) -> None:
    """Render Tab 2: Timeline (preserving separation of per-video relative timelines)."""
    st.subheader("Activity Timeline & Daily Time Blocks")

    session_options: list[int | None] = [None] + sessions_df["id"].astype(int).tolist()
    session_labels = {
        int(row["id"]): f"#{int(row['id'])} — {Path(str(row['source_file'])).name}"
        for _, row in sessions_df.iterrows()
    }

    default_sess_idx = (
        session_options.index(selected_session_id)
        if selected_session_id in session_options
        else 0
    )

    # Sync Tab 2 session filter & axis mode when sidebar Session Scope changes
    if (
        "_timeline_last_sidebar_session" not in st.session_state
        or st.session_state["_timeline_last_sidebar_session"] != selected_session_id
    ):
        st.session_state["_timeline_last_sidebar_session"] = selected_session_id
        st.session_state["timeline_session_filter"] = selected_session_id
        st.session_state["timeline_axis_mode"] = (
            "Wall-Clock Time" if selected_session_id is None else "Video Seconds (ts_s)"
        )

    c_sess, c_cls, c_mode, c_bin = st.columns([1.3, 1.3, 1.0, 0.9])
    with c_sess:
        tab_session_id = st.selectbox(
            "Timeline Session Filter",
            options=session_options,
            format_func=lambda sid: "All Sessions" if sid is None else session_labels.get(sid, f"#{sid}"),
            key="timeline_session_filter",
        )
    with c_cls:
        available_cls = selected_classes or sorted(
            filtered_events["class"].unique().tolist() if not filtered_events.empty else []
        )
        tab_classes = st.multiselect(
            "Timeline Animal Class Filter",
            options=available_cls,
            default=available_cls,
            key="timeline_class_filter",
        )
    with c_mode:
        axis_mode = st.radio(
            "Time Axis",
            options=["Wall-Clock Time", "Video Seconds (ts_s)"],
            key="timeline_axis_mode",
        )

    tab_events = filtered_events.copy()
    if tab_session_id is not None and not tab_events.empty:
        tab_events = tab_events[tab_events["session_id"] == tab_session_id]
    if tab_classes and not tab_events.empty:
        tab_events = tab_events[tab_events["class"].isin(tab_classes)]
    elif not tab_classes:
        tab_events = tab_events.iloc[0:0]

    # CRITICAL RULE: Never combine relative video-second timelines from different sessions.
    if axis_mode == "Video Seconds (ts_s)" and tab_session_id is None:
        if len(sessions_df) > 1 or (not tab_events.empty and tab_events["session_id"].nunique() > 1):
            st.info(
                "Relative video-second timelines (`ts_s`) belong to individual recordings and "
                "cannot be combined across different sessions. Select a specific session above "
                "to view Video Seconds, or switch to Wall-Clock Time."
            )
            single_options = sessions_df["id"].astype(int).tolist()
            if not single_options:
                return
            chosen_single = st.selectbox(
                "Choose a Single Session for Video-Second Timeline",
                options=single_options,
                format_func=lambda sid: session_labels.get(sid, f"#{sid}"),
                key="timeline_single_session_fallback",
            )
            tab_events = tab_events[tab_events["session_id"] == chosen_single]

    with c_bin:
        if axis_mode == "Video Seconds (ts_s)":
            bin_sec = st.selectbox("Bin Width", options=[1.0, 5.0, 15.0, 30.0], index=0)
            tl_df = activity_timeline(tab_events, mode="video_seconds", bin_seconds=float(bin_sec))
            x_label = f"Video Time (seconds, {bin_sec:g}s bins)"
        else:
            freq_label = st.selectbox("Interval", options=["1min", "15min", "1h", "1D"], index=0)
            tl_df = activity_timeline(tab_events, mode="wall_clock", freq=freq_label)
            x_label = f"Timestamp ({freq_label} intervals, UTC)"

    if tl_df.empty:
        st.info("No appearance events available for the selected Timeline filters.")
    else:
        peak_idx = int(tl_df["count"].idxmax())
        peak_row = tl_df.loc[peak_idx]
        st.markdown(
            f"""
            <div class="highlight-banner">
                <strong>Busiest Interval:</strong> <code>{peak_row['time_bucket']}</code>
                &mdash; <strong>{int(peak_row['count'])}</strong> appearance(s)
                (<em>{peak_row['classes']}</em>)
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            build_timeline_chart(tl_df, x_label=x_label, busiest_bucket=peak_row["time_bucket"]),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    st.markdown("---")
    tb_df = activity_by_time_block(tab_events)
    col_chart, col_tbl = st.columns([1.4, 1.0], gap="large")
    with col_chart:
        st.plotly_chart(build_time_block_chart(tb_df), width="stretch", config=PLOTLY_CONFIG)
    with col_tbl:
        st.markdown("**Daily Time-Block Breakdown**")
        display_tb = tb_df.rename(
            columns={
                "time_block": "Time Block",
                "hour_range": "Hours (UTC)",
                "count": "Appearances",
                "percentage": "Share (%)",
            }
        )
        st.dataframe(display_tb, width="stretch", hide_index=True)


def _render_zones_tab(
    filtered_events: pd.DataFrame,
    scoped_zones: pd.DataFrame,
) -> None:
    """Render Tab 3: Zones."""
    by_zone_df = appearances_by_zone(filtered_events, zones_df=scoped_zones)

    busiest_zone_val, busiest_zone_sub = format_busiest_zone_kpi(by_zone_df)
    active_zone_count = len(by_zone_df)
    overall_zone_conf = average_confidence(filtered_events)

    z1, z2, z3 = st.columns(3)
    with z1:
        render_kpi_card("Most Active Zone", busiest_zone_val, busiest_zone_sub)
    with z2:
        render_kpi_card(
            "Monitoring Zones",
            str(active_zone_count),
            "Configured zones in current scope",
        )
    with z3:
        render_kpi_card(
            "Overall Zone Avg Confidence",
            f"{overall_zone_conf * 100:.1f}%" if not filtered_events.empty else "0.0%",
            f"Mean score: {overall_zone_conf:.3f}",
        )

    if by_zone_df.empty:
        st.info("No monitoring zones are stored for the selected scope.")
        return

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.plotly_chart(build_zone_bar_chart(by_zone_df), width="stretch", config=PLOTLY_CONFIG)
    with c_right:
        if filtered_events.empty:
            st.info("No zone entry events match the current filters for class comparison.")
        else:
            st.plotly_chart(
                build_zone_class_grouped_chart(filtered_events, zones_df=scoped_zones),
                width="stretch",
                config=PLOTLY_CONFIG,
            )

    st.markdown("---")
    heat_axis = st.radio(
        "Heatmap Comparison Dimension",
        options=["Zone x Animal Class", "Zone x Time Block"],
        horizontal=True,
        key="zone_heatmap_axis",
    )
    axis_key = "time_block" if heat_axis == "Zone x Time Block" else "class"
    st.plotly_chart(
        build_zone_heatmap(filtered_events, zones_df=scoped_zones, axis_mode=axis_key),
        width="stretch",
        config=PLOTLY_CONFIG,
    )

    st.markdown("**Zone Configuration & Performance Details**")
    details_df = parse_zone_details_table(by_zone_df, scoped_zones)
    st.dataframe(details_df, width="stretch", hide_index=True)


def _render_review_tab(
    filtered_events: pd.DataFrame,
    review_scope_events: pd.DataFrame,
    sessions_df: pd.DataFrame,
    zones_df: pd.DataFrame,
    selected_session_id: int | None,
) -> None:
    """Render Tab 4: Review (with independent low-confidence threshold slider)."""
    conf_stats = confidence_summary_stats(filtered_events)

    # Independent low-confidence threshold (default 0.60, unaffected by sidebar min confidence)
    low_conf_threshold = st.slider(
        "Low-Confidence Review Threshold (independent of sidebar Min Detection Confidence)",
        min_value=0.35,
        max_value=0.95,
        value=0.60,
        step=0.05,
        key="review_low_conf_threshold",
    )
    flagged_df = low_confidence_events(review_scope_events, threshold=float(low_conf_threshold))

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card(
            "Mean Confidence",
            f"{conf_stats['mean']:.3f}",
            "Across filtered events",
        )
    with r2:
        render_kpi_card(
            "Median Confidence",
            f"{conf_stats['median']:.3f}",
            f"Std Dev: {conf_stats['std']:.3f}",
        )
    with r3:
        render_kpi_card(
            "Min / Max Confidence",
            f"{conf_stats['min']:.2f} / {conf_stats['max']:.2f}" if not filtered_events.empty else "0.00 / 0.00",
            "Observed score span",
        )
    with r4:
        render_kpi_card(
            "Low-Confidence Flagged",
            str(len(flagged_df)),
            f"Events below {low_conf_threshold:.2f} (all confidences)",
        )

    if filtered_events.empty:
        st.info("No events match the global filters for confidence distribution plots.")
    else:
        dist_df = confidence_distribution(filtered_events)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.plotly_chart(build_confidence_distribution_chart(dist_df), width="stretch", config=PLOTLY_CONFIG)
        with c2:
            fig_cls_conf, _ = build_confidence_by_class_chart(filtered_events)
            st.plotly_chart(fig_cls_conf, width="stretch", config=PLOTLY_CONFIG)

    st.markdown("---")
    st.subheader(f"Low-Confidence Event Review (< {low_conf_threshold:.2f})")
    s1, s2 = st.columns([1.2, 1.0])
    with s1:
        sort_by = st.selectbox(
            "Sort Review Table By",
            options=["Confidence", "Animal Class", "Session"],
            index=0,
            key="review_sort_by",
        )
    with s2:
        sort_order = st.radio(
            "Sort Direction",
            options=["Ascending (Lowest First)", "Descending"],
            index=0,
            horizontal=True,
            key="review_sort_dir",
        )
    ascending = sort_order.startswith("Ascending")

    if flagged_df.empty:
        st.info(
            f"No appearance events fell below the {low_conf_threshold:.2f} threshold "
            "for the active session, class, and zone selection."
        )
    else:
        review_table = prepare_review_table(flagged_df, sort_by=sort_by, ascending=ascending)
        st.dataframe(review_table, width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Session History & Filtered Event Export")

    sessions_scope = (
        sessions_df[sessions_df["id"] == selected_session_id]
        if (selected_session_id is not None and not sessions_df.empty)
        else sessions_df
    )
    comp_df = compare_sessions(sessions_scope, filtered_events)
    if comp_df.empty:
        st.info("No recorded sessions found in SQLite yet.")
    else:
        st.dataframe(comp_df, width="stretch", hide_index=True)

        with st.expander("Inspect Individual Session Details"):
            insp_ids = comp_df["session_id"].astype(int).tolist()
            insp_id = st.selectbox(
                "Select Session ID to Inspect",
                options=insp_ids,
                key="review_inspect_session_id",
            )
            s_row = sessions_df[sessions_df["id"] == insp_id].iloc[0]
            st.write(
                f"**Source:** `{s_row['source_file']}` | "
                f"**Recorded:** `{s_row['recorded_at']}` | "
                f"**Duration:** `{float(s_row['duration_s']):.2f} s` | "
                f"**Model:** `{s_row['model_version']}`"
            )
            s_zones = zones_df[zones_df["session_id"] == insp_id] if not zones_df.empty else pd.DataFrame()
            if not s_zones.empty:
                st.markdown("**Configured Zones for Session:**")
                z_rows = []
                for _, zr in s_zones.iterrows():
                    try:
                        poly = json.loads(str(zr["polygon_json"]))
                        pts_count = len(poly.get("polygon", []))
                    except json.JSONDecodeError:
                        pts_count = 0
                    z_rows.append({"Zone DB ID": int(zr["id"]), "Name": zr["name"], "Vertices": pts_count})
                st.dataframe(pd.DataFrame(z_rows), width="stretch", hide_index=True)

            s_events = (
                review_scope_events[review_scope_events["session_id"] == insp_id]
                if not review_scope_events.empty
                else pd.DataFrame()
            )
            if s_events.empty:
                st.info(f"Session #{insp_id} has 0 matching appearance events.")
            else:
                st.markdown("**Session Appearance Events:**")
                st.dataframe(
                    prepare_review_table(s_events, sort_by="Session", ascending=True),
                    width="stretch",
                    hide_index=True,
                )

    export_df = prepare_review_table(filtered_events, sort_by=sort_by, ascending=ascending)
    st.download_button(
        label="Download Filtered Events CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_animal_events.csv",
        mime="text/csv",
        disabled=export_df.empty,
    )


def _render_forecast_tab(
    filtered_events: pd.DataFrame,
    sessions_df: pd.DataFrame,
    selected_session_id: int | None,
) -> None:
    """Render Tab 5: Forecast & Anomalies using actual SQLite history."""
    st.subheader("Activity Forecasting & Anomaly Detection")

    sessions_scope = (
        sessions_df[sessions_df["id"] == selected_session_id]
        if (selected_session_id is not None and not sessions_df.empty)
        else sessions_df
    )
    if selected_session_id is not None:
        st.info(
            "Forecasting and anomaly baselines work best across multiple sessions. "
            "Currently scoped to a single session from the sidebar."
        )

    c_gran, c_freq, c_hor, c_z = st.columns([1.2, 0.9, 1.0, 1.1])
    with c_gran:
        gran_label = st.radio(
            "Analysis Granularity",
            options=["Session Sequence (Rate/min)", "Recorded Time Buckets"],
            index=0,
            horizontal=True,
            key="forecast_granularity",
        )
    granularity = "session" if gran_label.startswith("Session") else "time_bucket"

    with c_freq:
        bucket_freq = st.selectbox(
            "Time Bucket Size",
            options=["1h", "1D", "15min"],
            index=0,
            disabled=(granularity == "session"),
            key="forecast_bucket_freq",
        )
    with c_hor:
        horizon = st.slider(
            "Forecast Horizon (Steps)",
            min_value=1,
            max_value=7,
            value=3,
            key="forecast_horizon",
        )
    with c_z:
        default_z = min(3.5, max(1.0, float(_get_default_z_threshold())))
        z_threshold = st.slider(
            "Anomaly Z-Score Threshold",
            min_value=1.0,
            max_value=3.5,
            value=default_z,
            step=0.25,
            key="forecast_z_threshold",
        )

    fc = forecast_activity(
        sessions_scope,
        filtered_events,
        granularity=granularity,
        horizon=int(horizon),
        freq=bucket_freq,
    )
    anom = detect_anomalies(
        sessions_scope,
        filtered_events,
        granularity=granularity,
        freq=bucket_freq,
        z_threshold=float(z_threshold),
    )
    peak = predict_peak_time_block(sessions_scope, filtered_events)

    y_axis_label = "Appearances / Minute" if granularity == "session" else "Appearances / Bucket"

    if not fc.is_sufficient:
        st.info(f"**Insufficient Historical Data:** {fc.reason}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Recorded Sessions", f"{fc.current_sessions} / {fc.required_sessions} min")
        m2.metric("Matching Appearances", f"{fc.current_events} / {fc.required_events} min")
        m3.metric("Recorded Intervals", f"{fc.current_buckets} / {fc.required_buckets} min")
        st.caption(
            "No forecast curve is shown because minimum historical safeguards are not met. "
            "Process additional recordings via `python -m src.zone_counter <video_path>` to unlock forecasts."
        )
    else:
        st.markdown(
            f"""
            <div class="rule-callout">
                <h4>{fc.reliability_label}</h4>
                <ul>
                    <li><strong>Historical vs. Future:</strong> Solid points represent observed SQLite records; dashed points show statistical estimates with an approximate uncertainty range.</li>
                    <li><strong>Disclaimer:</strong> {fc.disclaimer}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fut_rows = fc.series_df[fc.series_df["series_type"] == "Estimated Forecast"]
        next_est = float(fut_rows.iloc[0]["value"]) if not fut_rows.empty else 0.0
        next_low = float(fut_rows.iloc[0]["lower_bound"]) if not fut_rows.empty else 0.0
        next_high = float(fut_rows.iloc[0]["upper_bound"]) if not fut_rows.empty else 0.0

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Activity Trend",
                fc.trend_direction,
                f"Slope: {fc.slope:+.3f} (R² = {fc.r_squared:.2f})",
            )
        with k2:
            render_kpi_card(
                "Next-Step Estimate",
                f"{next_est:.2f}",
                f"Approx. range: {next_low:.2f} – {next_high:.2f}",
            )
        with k3:
            render_kpi_card(
                "Peak Window Estimate",
                peak.predicted_label,
                f"{peak.expected_share_pct:.1f}% share" if peak.is_sufficient else "Insufficient block spread",
            )
        with k4:
            anom_val = str(len(anom.anomalies_df)) if anom.is_sufficient else "N/A"
            anom_sub = (
                f"Using |z| >= {anom.z_threshold:.2f}"
                if anom.is_sufficient
                else "Insufficient baseline"
            )
            render_kpi_card("Anomalies Flagged", anom_val, anom_sub)

        st.plotly_chart(
            build_forecast_chart(fc.series_df, y_label=y_axis_label),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

        with st.expander("View Historical vs. Forecast Values Table"):
            st.dataframe(fc.series_df, width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader(f"Statistical Anomaly Detection (Threshold: |z| >= {anom.z_threshold:.2f})")
    if not anom.is_sufficient:
        st.info(anom.reason)
    else:
        st.caption(
            f"**{anom.reliability_label}** | "
            f"Baseline Mean: `{anom.baseline_mean:.3f}` | Std Dev: `{anom.baseline_std:.3f}` | "
            f"Median: `{anom.baseline_median:.3f}` | MAD: `{anom.baseline_mad:.3f}`"
        )
        st.plotly_chart(
            build_anomaly_chart(anom.observations_df, anom.baseline_mean, y_label=y_axis_label),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        if anom.anomalies_df.empty:
            st.info(f"No statistical anomalies flagged above |z| >= {anom.z_threshold:.2f}.")
        else:
            st.dataframe(
                anom.anomalies_df[
                    ["label", "value", "z_score", "modified_z", "anomaly_type", "explanation"]
                ],
                width="stretch",
                hide_index=True,
            )

    st.markdown("---")
    st.subheader("Daily Time-Block Recording Coverage & Peak Estimate")
    if not peak.is_sufficient:
        st.info(peak.reason)
    else:
        st.success(f"**Estimated Peak Window:** `{peak.predicted_label}` — {peak.reason}")

    if peak.unrecorded_blocks:
        st.caption(
            "Unrecorded time blocks (marked `No Recordings` rather than 0 activity): "
            + ", ".join(peak.unrecorded_blocks)
        )
    st.dataframe(peak.block_summary_df, width="stretch", hide_index=True)


def main(db_path: str | None = None) -> None:
    """Run the Streamlit Animal Detection & Activity Monitoring dashboard."""
    st.set_page_config(
        page_title="Animal Detection & Activity Monitoring",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_dark_monochrome_theme()

    db_arg = db_path or os.environ.get("ANIMAL_MONITOR_DB_PATH")
    sessions_df, zones_df, events_df, resolved_db_path = _load_sqlite_snapshot(db_arg)
    target_classes = _get_target_classes()
    outputs_dir = _get_outputs_dir()

    # Sidebar controls
    with st.sidebar:
        st.title("Animal Monitor")
        st.caption("YOLO26n • ByteTrack • SQLite")
        st.markdown("---")

        st.markdown("**Database Status**")
        st.caption(f"`{resolved_db_path}`")
        sb_c1, sb_c2 = st.columns(2)
        sb_c1.metric("Sessions", len(sessions_df))
        sb_c2.metric("Events", len(events_df))
        if st.button("Refresh Data", width="stretch"):
            st.cache_data.clear()
            st.rerun()

        st.markdown("---")
        st.markdown("**Global Filters**")

        session_options: list[int | None] = [None] + (
            sessions_df["id"].astype(int).tolist() if not sessions_df.empty else []
        )
        session_labels = {
            int(r["id"]): f"#{int(r['id'])} — {Path(str(r['source_file'])).name}"
            for _, r in sessions_df.iterrows()
        }
        selected_session_id = st.selectbox(
            "Session Scope",
            options=session_options,
            format_func=lambda sid: "All Sessions" if sid is None else session_labels.get(sid, f"#{sid}"),
            key="sidebar_session_scope",
        )

        observed_classes = (
            events_df["class"].dropna().astype(str).str.lower().unique().tolist()
            if not events_df.empty
            else []
        )
        class_options = list(dict.fromkeys(target_classes + observed_classes))
        selected_classes = st.multiselect(
            "Animal Classes",
            options=class_options,
            default=class_options,
            key="sidebar_animal_classes",
        )

        zone_options = (
            list(dict.fromkeys(zones_df["name"].dropna().astype(str).tolist()))
            if not zones_df.empty
            else []
        )
        selected_zones = st.multiselect(
            "Monitoring Zones",
            options=zone_options,
            default=zone_options,
            key="sidebar_monitoring_zones",
        )

        min_confidence = st.slider(
            "Min Detection Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key="sidebar_min_confidence",
            help="General dashboard filter (independent of Tab 4 Review threshold).",
        )

        st.markdown("---")
        st.markdown("**System Info**")
        st.caption("Detector: `yolo26n.pt` | Tracker: `ByteTrack`")
        st.caption("Predictive analytics: Phase 7 active")

    # Header
    scope_label = (
        "All Sessions"
        if selected_session_id is None
        else session_labels.get(selected_session_id, f"Session #{selected_session_id}")
    )
    st.title("Animal Detection & Activity Monitoring System")
    st.caption(
        f"Scope: **{scope_label}** | "
        f"Classes: **{len(selected_classes)}/{len(class_options)}** | "
        f"Zones: **{len(selected_zones)}/{len(zone_options)}** | "
        f"Min Confidence: **{min_confidence:.2f}**"
    )

    if sessions_df.empty:
        st.info(
            "Your SQLite database currently has **0 recorded video sessions**. "
            "Run `python -m src.zone_counter data/videos/multi_animals_sample.mp4` "
            "to process a video and populate the dashboard."
        )
        return

    filtered_events, scoped_zones = _apply_scope_filters(
        events_df,
        zones_df,
        session_id=selected_session_id,
        selected_classes=selected_classes,
        selected_zones=selected_zones,
        min_confidence=min_confidence,
    )
    # Keep Review tab independent of sidebar Min Detection Confidence
    review_scope_events, _ = _apply_scope_filters(
        events_df,
        zones_df,
        session_id=selected_session_id,
        selected_classes=selected_classes,
        selected_zones=selected_zones,
        min_confidence=None,
    )

    tab_overview, tab_timeline, tab_zones, tab_review, tab_forecast = st.tabs(
        ["Overview", "Timeline", "Zones", "Review", "Forecast & Anomalies"]
    )

    with tab_overview:
        _render_overview_tab(
            filtered_events=filtered_events,
            scoped_zones=scoped_zones,
            sessions_df=sessions_df,
            selected_session_id=selected_session_id,
            target_classes=target_classes,
            outputs_dir=outputs_dir,
            all_events_df=events_df,
            all_zones_df=zones_df,
        )

    with tab_timeline:
        _render_timeline_tab(
            filtered_events=filtered_events,
            sessions_df=sessions_df,
            selected_session_id=selected_session_id,
            selected_classes=selected_classes,
        )

    with tab_zones:
        _render_zones_tab(
            filtered_events=filtered_events,
            scoped_zones=scoped_zones,
        )

    with tab_review:
        _render_review_tab(
            filtered_events=filtered_events,
            review_scope_events=review_scope_events,
            sessions_df=sessions_df,
            zones_df=zones_df,
            selected_session_id=selected_session_id,
        )

    with tab_forecast:
        _render_forecast_tab(
            filtered_events=filtered_events,
            sessions_df=sessions_df,
            selected_session_id=selected_session_id,
        )


if __name__ == "__main__":
    main()
