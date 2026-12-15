"""Dark monochrome styling and Plotly layout helpers for the Phase 6 dashboard."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

BG_PRIMARY = "#0B0D10"
BG_SURFACE = "#14171C"
BG_ELEVATED = "#1B2028"
BORDER_SUBTLE = "#262B34"
TEXT_PRIMARY = "#F3F4F6"
TEXT_MUTED = "#9CA3AF"
ACCENT_PRIMARY = "#F9FAFB"
ACCENT_MUTED = "#4B5563"

PLOTLY_CONFIG: dict[str, object] = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

# Distinct monochrome-slate tones that remain legible on dark surfaces
CLASS_PALETTE: dict[str, str] = {
    "bird": "#E5E7EB",
    "cat": "#CBD5E1",
    "dog": "#94A3B8",
    "horse": "#64748B",
    "cow": "#475569",
}
FALLBACK_SERIES_COLORS = ["#F3F4F6", "#CBD5E1", "#94A3B8", "#64748B", "#475569", "#334155"]
MONOCHROME_HEATSCALE = [
    [0.0, "#14171C"],
    [0.35, "#334155"],
    [0.7, "#94A3B8"],
    [1.0, "#F9FAFB"],
]


def apply_dark_monochrome_theme() -> None:
    """Inject cohesive dark monochrome CSS for KPI cards, callouts, and tabs."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG_PRIMARY};
            color: {TEXT_PRIMARY};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {BG_SURFACE};
            border-right: 1px solid {BORDER_SUBTLE};
        }}
        .kpi-card {{
            background: linear-gradient(180deg, {BG_ELEVATED} 0%, {BG_SURFACE} 100%);
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            min-height: 128px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-sizing: border-box;
        }}
        .kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {TEXT_MUTED};
            margin-bottom: 0.35rem;
            overflow-wrap: break-word;
            word-break: normal;
        }}
        .kpi-value {{
            font-size: clamp(1.10rem, 1.7vw, 1.55rem);
            font-weight: 700;
            color: {ACCENT_PRIMARY};
            line-height: 1.25;
            margin-bottom: 0.3rem;
            overflow-wrap: normal;
            word-break: normal;
        }}
        .kpi-sub {{
            font-size: 0.80rem;
            color: {TEXT_MUTED};
            overflow-wrap: break-word;
            word-break: normal;
        }}
        span[data-baseweb="tag"] {{
            background-color: {BG_ELEVATED} !important;
            border: 1px solid {ACCENT_MUTED} !important;
            color: {TEXT_PRIMARY} !important;
        }}
        span[data-baseweb="tag"] span,
        span[data-baseweb="tag"] svg {{
            color: {TEXT_PRIMARY} !important;
            fill: {TEXT_PRIMARY} !important;
        }}
        .rule-callout {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-left: 4px solid {ACCENT_PRIMARY};
            border-radius: 8px;
            padding: 0.9rem 1.15rem;
            margin: 0.75rem 0 1rem 0;
        }}
        .rule-callout h4 {{
            margin: 0 0 0.4rem 0;
            font-size: 0.95rem;
            color: {ACCENT_PRIMARY};
        }}
        .rule-callout ul {{
            margin: 0;
            padding-left: 1.2rem;
            color: {TEXT_PRIMARY};
            font-size: 0.88rem;
        }}
        .highlight-banner {{
            background-color: {BG_ELEVATED};
            border: 1px solid {BORDER_SUBTLE};
            border-left: 4px solid {ACCENT_PRIMARY};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.75rem;
            font-size: 0.92rem;
            color: {TEXT_PRIMARY};
        }}
        div[data-baseweb="tab-list"] {{
            gap: 0.5rem;
            border-bottom: 1px solid {BORDER_SUBTLE};
            padding-bottom: 0.25rem;
        }}
        button[data-baseweb="tab"] {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 6px;
            padding: 0.45rem 1rem;
            color: {TEXT_MUTED};
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: {BG_ELEVATED};
            border-color: {ACCENT_PRIMARY};
            color: {ACCENT_PRIMARY};
            font-weight: 600;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_layout(
    fig: go.Figure,
    title: str,
    height: int = 360,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
) -> go.Figure:
    """Apply consistent dark monochrome Plotly styling to any figure."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=TEXT_PRIMARY),
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=BG_SURFACE,
        font=dict(color=TEXT_PRIMARY, size=12),
        margin=dict(l=48, r=36, t=64, b=48),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=BORDER_SUBTLE,
            zerolinecolor=BORDER_SUBTLE,
            linecolor=BORDER_SUBTLE,
            automargin=True,
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=BORDER_SUBTLE,
            zerolinecolor=BORDER_SUBTLE,
            linecolor=BORDER_SUBTLE,
            automargin=True,
        ),
        legend=dict(
            bgcolor="rgba(20,23,28,0.85)",
            bordercolor=BORDER_SUBTLE,
            borderwidth=1,
            font=dict(color=TEXT_PRIMARY),
        ),
    )
    return fig
