"""Plotly chart builders for the Phase 6 Streamlit dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.ui.theme import (
    ACCENT_MUTED,
    ACCENT_PRIMARY,
    BG_SURFACE,
    CLASS_PALETTE,
    FALLBACK_SERIES_COLORS,
    MONOCHROME_HEATSCALE,
    TEXT_PRIMARY,
    apply_plotly_layout,
)
from src.analytics import DEFAULT_TIME_BLOCKS, appearances_by_class


def build_class_bar_chart(by_class_df: pd.DataFrame) -> go.Figure:
    """Build bar chart of appearance counts per animal class."""
    df = by_class_df.copy()
    df["label"] = df["animal_class"].str.capitalize()
    colors = [CLASS_PALETTE.get(c, "#94A3B8") for c in df["animal_class"]]

    max_y = max(1, int(df["count"].max())) if not df.empty else 1
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["label"],
                y=df["count"],
                text=df["count"],
                textposition="outside",
                cliponaxis=False,
                marker_color=colors,
                hovertemplate="<b>%{x}</b><br>Appearances: %{y}<extra></extra>",
            )
        ]
    )
    fig = apply_plotly_layout(
        fig,
        title="Appearances by Animal Class",
        xaxis_title="Animal Class",
        yaxis_title="Appearances",
    )
    fig.update_yaxes(range=[0, max_y * 1.25])
    return fig


def build_class_donut_chart(by_class_df: pd.DataFrame, total_count: int) -> go.Figure:
    """Build donut chart of animal category shares with total count centered."""
    active = by_class_df[by_class_df["count"] > 0].copy()
    labels = active["animal_class"].str.capitalize().tolist()
    values = active["count"].tolist()
    colors = [CLASS_PALETTE.get(c, "#94A3B8") for c in active["animal_class"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color=BG_SURFACE, width=2)),
                textinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"Total<br><b>{total_count}</b>",
        x=0.5,
        y=0.5,
        font=dict(size=16, color=TEXT_PRIMARY),
        showarrow=False,
    )
    return apply_plotly_layout(fig, title="Animal Class Share (%)")


def build_timeline_chart(
    timeline_df: pd.DataFrame,
    x_label: str,
    busiest_bucket: object | None = None,
) -> go.Figure:
    """Build appearances-over-time bar chart highlighting the busiest interval."""
    df = timeline_df.copy()
    df["bucket_str"] = df["time_bucket"].astype(str)
    busiest_str = str(busiest_bucket) if busiest_bucket is not None else None

    colors = [
        ACCENT_PRIMARY if b == busiest_str else ACCENT_MUTED
        for b in df["bucket_str"]
    ]

    max_y = max(1, int(df["count"].max())) if not df.empty else 1
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["bucket_str"],
                y=df["count"],
                text=df["count"],
                textposition="outside",
                cliponaxis=False,
                width=0.45 if len(df) == 1 else None,
                customdata=df["classes"],
                marker_color=colors,
                hovertemplate=(
                    "<b>Interval: %{x}</b><br>"
                    "Appearances: %{y}<br>"
                    "Classes: %{customdata}<extra></extra>"
                ),
            )
        ]
    )
    fig = apply_plotly_layout(
        fig,
        title="Appearances Over Time (Peak Highlighted)",
        xaxis_title=x_label,
        yaxis_title="Appearances",
        height=380,
    )
    fig.update_yaxes(range=[0, max_y * 1.25])
    return fig


def build_time_block_chart(time_blocks_df: pd.DataFrame) -> go.Figure:
    """Build Morning/Afternoon/Evening/Night bar chart highlighting peak block(s)."""
    df = time_blocks_df.copy()
    max_cnt = int(df["count"].max()) if not df.empty else 0
    colors = [
        ACCENT_PRIMARY if (max_cnt > 0 and int(c) == max_cnt) else ACCENT_MUTED
        for c in df["count"]
    ]

    max_y = max(1, max_cnt)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["time_block"],
                y=df["count"],
                text=[f"{c} ({p:.1f}%)" for c, p in zip(df["count"], df["percentage"])],
                textposition="outside",
                cliponaxis=False,
                customdata=df["hour_range"],
                marker_color=colors,
                hovertemplate=(
                    "<b>%{x}</b> (%{customdata})<br>"
                    "Appearances: %{y}<extra></extra>"
                ),
            )
        ]
    )
    fig = apply_plotly_layout(
        fig,
        title="Activity by Daily Time Block",
        xaxis_title="Time Block",
        yaxis_title="Appearances",
    )
    fig.update_yaxes(range=[0, max_y * 1.25])
    return fig


def build_zone_bar_chart(by_zone_df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart comparing total appearances across monitoring zones."""
    df = by_zone_df.sort_values(by="count", ascending=True).copy()
    max_x = max(1, int(df["count"].max())) if not df.empty else 1
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["count"],
                y=df["zone_name"],
                orientation="h",
                text=[f"{c} ({p:.1f}%)" for c, p in zip(df["count"], df["percentage"])],
                textposition="outside",
                cliponaxis=False,
                marker_color=ACCENT_PRIMARY,
                hovertemplate="<b>%{y}</b><br>Appearances: %{x}<extra></extra>",
            )
        ]
    )
    fig = apply_plotly_layout(
        fig,
        title="Zone-wise Animal Appearances",
        xaxis_title="Appearances",
        yaxis_title="Monitoring Zone",
    )
    fig.update_xaxes(range=[0, max_x * 1.38])
    return fig


def build_zone_class_grouped_chart(
    events_df: pd.DataFrame,
    zones_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build grouped bar chart comparing animal classes across monitoring zones."""
    zone_names = []
    if zones_df is not None and not zones_df.empty and "name" in zones_df.columns:
        zone_names = list(dict.fromkeys(zones_df["name"].dropna().astype(str).tolist()))

    if events_df.empty:
        fig = go.Figure()
        return apply_plotly_layout(fig, title="Zone vs. Animal Class Breakdown")

    pivot = (
        events_df.groupby(["zone_name", "class"])
        .size()
        .unstack(fill_value=0)
    )
    for z in zone_names:
        if z not in pivot.index:
            pivot.loc[z] = 0
    pivot = pivot.sort_index()

    fig = go.Figure()
    for idx, cls_name in enumerate(sorted(pivot.columns)):
        color = CLASS_PALETTE.get(cls_name, FALLBACK_SERIES_COLORS[idx % len(FALLBACK_SERIES_COLORS)])
        fig.add_trace(
            go.Bar(
                name=str(cls_name).capitalize(),
                x=pivot.index.tolist(),
                y=pivot[cls_name].tolist(),
                marker_color=color,
            )
        )
    fig.update_layout(barmode="group")
    return apply_plotly_layout(
        fig,
        title="Zone vs. Animal Class Comparison",
        xaxis_title="Monitoring Zone",
        yaxis_title="Appearances",
    )


def build_zone_heatmap(
    events_df: pd.DataFrame,
    zones_df: pd.DataFrame | None = None,
    axis_mode: str = "class",
) -> go.Figure:
    """Build Plotly heatmap of zone activity by animal class or daily time block."""
    all_zones: list[str] = []
    if zones_df is not None and not zones_df.empty and "name" in zones_df.columns:
        all_zones = list(dict.fromkeys(zones_df["name"].dropna().astype(str).tolist()))
    if not events_df.empty and "zone_name" in events_df.columns:
        for z in events_df["zone_name"].dropna().astype(str).tolist():
            if z not in all_zones:
                all_zones.append(z)

    if not all_zones:
        return apply_plotly_layout(go.Figure(), title="Zone Activity Heatmap", height=320)

    if axis_mode == "time_block":
        x_cols = list(DEFAULT_TIME_BLOCKS.keys())
        work = events_df.copy()
        if not work.empty and "event_time" in work.columns:
            hours = pd.to_datetime(work["event_time"], errors="coerce", utc=True).dt.hour

            def _map_block(h: float) -> str:
                if pd.isna(h):
                    return "Other"
                hi = int(h)
                for lbl, (s, e) in DEFAULT_TIME_BLOCKS.items():
                    if s <= hi < e:
                        return lbl
                return "Other"

            work["_x"] = hours.map(_map_block)
        else:
            work["_x"] = pd.Series(dtype=str)
        x_title = "Time Block"
        chart_title = "Zone Activity Heatmap (Zone x Time Block)"
    else:
        class_df = appearances_by_class(events_df, include_zero_classes=True)
        x_cols = [str(c) for c in class_df["animal_class"].tolist()]
        work = events_df.copy()
        work["_x"] = work["class"].astype(str).str.lower() if not work.empty else pd.Series(dtype=str)
        x_title = "Animal Class"
        chart_title = "Zone Activity Heatmap (Zone x Animal Class)"

    matrix = pd.DataFrame(0, index=all_zones, columns=x_cols, dtype=int)
    if not work.empty and "zone_name" in work.columns:
        grouped = work.groupby(["zone_name", "_x"]).size()
        for (z_name, x_val), cnt in grouped.items():
            if z_name in matrix.index and x_val in matrix.columns:
                matrix.loc[z_name, x_val] = int(cnt)

    x_labels = [c.capitalize() for c in matrix.columns]
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=matrix.to_numpy(),
                x=x_labels,
                y=matrix.index.tolist(),
                colorscale=MONOCHROME_HEATSCALE,
                text=matrix.to_numpy(),
                texttemplate="%{text}",
                textfont=dict(size=13),
                hovertemplate="Zone: %{y}<br>Category: %{x}<br>Appearances: %{z}<extra></extra>",
                colorbar=dict(title="Count"),
            )
        ]
    )
    return apply_plotly_layout(
        fig,
        title=chart_title,
        xaxis_title=x_title,
        yaxis_title="Monitoring Zone",
        height=340,
    )


def build_confidence_distribution_chart(dist_df: pd.DataFrame) -> go.Figure:
    """Build bar chart of confidence score intervals from confidence_distribution()."""
    max_y = max(1, int(dist_df["count"].max())) if not dist_df.empty else 1
    fig = go.Figure(
        data=[
            go.Bar(
                x=dist_df["confidence_range"],
                y=dist_df["count"],
                text=[f"{c} ({p:.1f}%)" for c, p in zip(dist_df["count"], dist_df["percentage"])],
                textposition="outside",
                cliponaxis=False,
                marker_color=ACCENT_PRIMARY,
                hovertemplate="Range: %{x}<br>Events: %{y}<extra></extra>",
            )
        ]
    )
    fig = apply_plotly_layout(
        fig,
        title="Confidence Distribution",
        xaxis_title="Confidence Interval",
        yaxis_title="Event Count",
    )
    fig.update_yaxes(range=[0, max_y * 1.25])
    return fig


def choose_confidence_chart_mode(events_df: pd.DataFrame) -> str:
    """Use box plot when at least one class has >= 2 observations, else average bar chart."""
    if events_df.empty or "class" not in events_df.columns or "confidence" not in events_df.columns:
        return "bar"
    valid = events_df.dropna(subset=["class", "confidence"])
    if valid.empty:
        return "bar"
    class_counts = valid.groupby("class")["confidence"].count()
    return "box" if bool((class_counts >= 2).any()) else "bar"


def build_confidence_by_class_chart(events_df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Build Plotly box plot when sufficient observations exist, else average bar chart."""
    valid = pd.DataFrame()
    if (
        events_df is not None
        and not events_df.empty
        and "class" in events_df.columns
        and "confidence" in events_df.columns
    ):
        work = events_df.copy()
        work["confidence"] = pd.to_numeric(work["confidence"], errors="coerce")
        valid = work.dropna(subset=["class", "confidence"]).copy()

    if valid.empty:
        fig = apply_plotly_layout(
            go.Figure(),
            title="Avg Confidence by Class",
            xaxis_title="Animal Class",
            yaxis_title="Average Confidence",
        )
        fig.update_yaxes(range=[0.0, 1.15])
        return fig, "bar"

    mode = choose_confidence_chart_mode(valid)
    valid["class_label"] = valid["class"].astype(str).str.capitalize()

    if mode == "box":
        fig = px.box(
            valid,
            x="class_label",
            y="confidence",
            points="all",
            color="class_label",
            color_discrete_sequence=FALLBACK_SERIES_COLORS,
        )
        fig.update_layout(showlegend=False)
        fig = apply_plotly_layout(
            fig,
            title="Confidence Spread by Class",
            xaxis_title="Animal Class",
            yaxis_title="Confidence Score",
        )
        fig.update_yaxes(range=[0.0, 1.08])
        return fig, "box"

    avg_df = (
        valid.groupby(["class", "class_label"], as_index=False)["confidence"]
        .mean()
        .sort_values(by="confidence", ascending=False)
    )
    colors = [CLASS_PALETTE.get(c, "#94A3B8") for c in avg_df["class"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=avg_df["class_label"],
                y=avg_df["confidence"].round(3),
                text=avg_df["confidence"].map(lambda v: f"{v:.3f}"),
                textposition="outside",
                cliponaxis=False,
                marker_color=colors,
                hovertemplate="<b>%{x}</b><br>Avg Confidence: %{y:.3f}<extra></extra>",
            )
        ]
    )
    fig = apply_plotly_layout(
        fig,
        title="Avg Confidence by Class",
        xaxis_title="Animal Class",
        yaxis_title="Average Confidence",
    )
    fig.update_yaxes(range=[0.0, 1.15])
    return fig, "bar"


def build_forecast_chart(
    series_df: pd.DataFrame,
    y_label: str,
) -> go.Figure:
    """Plot historical observations separately from estimated future values & uncertainty."""
    hist = series_df[series_df["series_type"] == "Historical"].copy()
    fut = series_df[series_df["series_type"] == "Estimated Forecast"].copy()

    fig = go.Figure()

    if not hist.empty:
        fig.add_trace(
            go.Scatter(
                x=hist["label"],
                y=hist["value"],
                mode="lines+markers",
                name="Historical (Observed)",
                line=dict(color="#94A3B8", width=2.5),
                marker=dict(size=8, color="#CBD5E1"),
                hovertemplate="<b>%{x}</b><br>Observed: %{y:.2f}<extra></extra>",
            )
        )

    if not fut.empty:
        # Shaded Approximate Uncertainty Range (never labeled as a guaranteed 95% interval)
        x_band = fut["label"].tolist() + fut["label"].tolist()[::-1]
        y_band = fut["upper_bound"].tolist() + fut["lower_bound"].tolist()[::-1]
        fig.add_trace(
            go.Scatter(
                x=x_band,
                y=y_band,
                fill="toself",
                fillcolor="rgba(249, 250, 251, 0.12)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Approximate Uncertainty Range",
                hoverinfo="skip",
            )
        )

        # Bridge visually from last historical point to future estimates
        if not hist.empty:
            bridge_x = [hist["label"].iloc[-1]] + fut["label"].tolist()
            bridge_y = [hist["value"].iloc[-1]] + fut["value"].tolist()
        else:
            bridge_x = fut["label"].tolist()
            bridge_y = fut["value"].tolist()

        fig.add_trace(
            go.Scatter(
                x=bridge_x,
                y=bridge_y,
                mode="lines+markers",
                name="Estimated Forecast",
                line=dict(color=ACCENT_PRIMARY, width=2.5, dash="dash"),
                marker=dict(size=8, symbol="diamond", color=ACCENT_PRIMARY),
                hovertemplate="<b>%{x}</b><br>Estimate: %{y:.2f}<extra></extra>",
            )
        )

        if not hist.empty:
            split_idx = len(hist) - 0.5
            fig.add_vline(
                x=split_idx,
                line_width=1.5,
                line_dash="dot",
                line_color="#64748B",
            )
            fig.add_annotation(
                x=split_idx,
                y=1.0,
                yref="paper",
                text="Forecast Start",
                showarrow=False,
                xanchor="left",
                font=dict(size=11, color="#CBD5E1"),
            )

    fig = apply_plotly_layout(
        fig,
        title="Historical Activity vs. Estimated Forecast",
        xaxis_title="Observation / Forecast Step",
        yaxis_title=y_label,
        height=390,
    )
    all_vals = pd.concat(
        [
            series_df["value"].dropna(),
            series_df["upper_bound"].dropna(),
        ]
    )
    max_y = max(1.0, float(all_vals.max())) if not all_vals.empty else 1.0
    fig.update_yaxes(range=[0.0, max_y * 1.2])
    return fig


def build_anomaly_chart(
    observations_df: pd.DataFrame,
    baseline_mean: float,
    y_label: str,
) -> go.Figure:
    """Plot observed intervals, baseline mean, and flagged Z-score anomalies."""
    normal = observations_df[~observations_df["is_anomaly"]]
    flagged = observations_df[observations_df["is_anomaly"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=observations_df["label"],
            y=observations_df["value"],
            mode="lines",
            name="Observed Trend",
            line=dict(color="#4B5563", width=1.5),
            hoverinfo="skip",
        )
    )
    if not normal.empty:
        fig.add_trace(
            go.Scatter(
                x=normal["label"],
                y=normal["value"],
                mode="markers",
                name="Normal",
                marker=dict(size=9, color="#94A3B8"),
                customdata=normal["z_score"],
                hovertemplate="<b>%{x}</b><br>Value: %{y:.2f}<br>Z-Score: %{customdata:+.2f}<extra></extra>",
            )
        )
    if not flagged.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged["label"],
                y=flagged["value"],
                mode="markers+text",
                name="Flagged Anomaly",
                text=flagged["anomaly_type"],
                textposition="top center",
                marker=dict(size=13, symbol="triangle-up", color=ACCENT_PRIMARY, line=dict(width=1.5, color="#94A3B8")),
                customdata=flagged["z_score"],
                hovertemplate="<b>%{x} (Anomaly)</b><br>Value: %{y:.2f}<br>Z-Score: %{customdata:+.2f}<extra></extra>",
            )
        )

    fig.add_hline(
        y=baseline_mean,
        line_dash="dot",
        line_color="#64748B",
        annotation_text=f"Baseline Mean ({baseline_mean:.2f})",
        annotation_position="bottom right",
    )

    fig = apply_plotly_layout(
        fig,
        title="Statistical Anomaly Detection",
        xaxis_title="Recorded Interval",
        yaxis_title=y_label,
        height=360,
    )
    max_y = max(1.0, float(observations_df["value"].max())) if not observations_df.empty else 1.0
    fig.update_yaxes(range=[0.0, max_y * 1.25])
    return fig
