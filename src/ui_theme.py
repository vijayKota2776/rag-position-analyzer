"""Shared light-mode analytical UI components and Plotly styling."""

from typing import Optional
import plotly.graph_objects as go
import streamlit as st

from src.data import CASE_STUDY_TITLE


PALETTE = {
    "primary": "#1D4ED8",      # Research Cobalt Blue
    "primary_light": "#DBEAFE",
    "emerald": "#059669",      # Best / Improvement
    "emerald_light": "#D1FAE5",
    "amber": "#D97706",        # Warning / Caution
    "amber_light": "#FEF3C7",
    "crimson": "#DC2626",      # Worst / Drop
    "crimson_light": "#FEE2E2",
    "slate_900": "#0F172A",
    "slate_700": "#334155",
    "slate_500": "#64748B",
    "slate_200": "#E2E8F0",
    "surface": "#FFFFFF",
    "bg": "#F8FAFC",
}


def apply_research_theme(page_title: str, page_subtitle: Optional[str] = None) -> None:
    """Apply consistent research-dashboard CSS and render page header + sidebar context."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .research-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .metric-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: 1.7rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .metric-delta {
            font-size: 0.82rem;
            margin-top: 0.3rem;
            font-weight: 500;
        }
        .badge {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .badge-blue { background: #DBEAFE; color: #1E40AF; }
        .badge-green { background: #D1FAE5; color: #065F46; }
        .badge-red { background: #FEE2E2; color: #991B1B; }
        .badge-amber { background: #FEF3C7; color: #92400E; }
        .section-caption {
            color: #475569;
            font-size: 0.94rem;
            margin-top: -0.35rem;
            margin-bottom: 1rem;
        }
        .case-study-banner {
            background: #FFFFFF;
            border-left: 4px solid #1D4ED8;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 0.75rem 1rem;
            margin-bottom: 1.1rem;
            font-size: 0.88rem;
            color: #334155;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### RAG Position Analyzer")
        st.caption(CASE_STUDY_TITLE)
        st.divider()

    st.title(page_title)
    if page_subtitle:
        st.markdown(f"<div class='section-caption'>{page_subtitle}</div>", unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    delta_text: str = "",
    delta_color: str = "#475569",
    tooltip: Optional[str] = None,
) -> None:
    """Render a clean metric card with optional tooltip icon."""
    title_attr = f" title='{tooltip}'" if tooltip else ""
    help_mark = " ⓘ" if tooltip else ""
    delta_html = (
        f"<div class='metric-delta' style='color:{delta_color};'>{delta_text}</div>"
        if delta_text
        else ""
    )
    st.markdown(
        f"""
        <div class="research-card"{title_attr}>
            <div class="metric-label">{label}{help_mark}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply consistent clean white-surface layout to Plotly charts."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=12),
        margin=dict(l=48, r=24, t=52, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig
