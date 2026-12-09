"""Page 2: Position Analysis."""

import plotly.graph_objects as go
import streamlit as st

from src.analysis import compute_position_summary, compute_quadratic_trend_series
from src.data import QUESTIONS_PER_POSITION
from src.statistics import compute_position_confidence_intervals
from src.ui_theme import PALETTE, apply_research_theme, render_kpi_card, style_plotly_figure

st.set_page_config(page_title="Position Analysis | RAG Position Analyzer", page_icon="📈", layout="wide")

apply_research_theme(
    page_title="Position Analysis (Positions 1–10)",
    page_subtitle="Detailed inspection of gold-chunk position sensitivity, U-shaped curve dynamics, and 95% confidence bounds.",
)

ci_df = compute_position_confidence_intervals()
summary = compute_position_summary(ci_df)
trend_df = compute_quadratic_trend_series(ci_df)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        label="Average Accuracy",
        value=f"{summary.average_accuracy_pct:.1f}%",
        delta_text=f"Mean across 10 slots (n={QUESTIONS_PER_POSITION} each)",
    )
with c2:
    render_kpi_card(
        label="Best Position",
        value=f"Position {summary.best_position}",
        delta_text=f"{summary.best_accuracy_pct:.0f}% accuracy (Primacy peak)",
        delta_color=PALETTE["emerald"],
    )
with c3:
    render_kpi_card(
        label="Worst Position",
        value=f"Position {summary.worst_position}",
        delta_text=f"{summary.worst_accuracy_pct:.0f}% accuracy (Middle trough)",
        delta_color=PALETTE["crimson"],
    )
with c4:
    render_kpi_card(
        label="Best-to-Worst Gap",
        value=f"{summary.accuracy_gap_pct_points:.1f} pp",
        delta_text=f"Drop from {summary.best_accuracy_pct:.0f}% to {summary.worst_accuracy_pct:.0f}%",
        delta_color=PALETTE["amber"],
    )

ctrl_col1, ctrl_col2 = st.columns(2)
with ctrl_col1:
    show_ci = st.checkbox("Show 95% Wald Confidence Intervals", value=True)
with ctrl_col2:
    show_quadratic = st.checkbox("Overlay U-Shaped Quadratic Trend", value=True)

fig = go.Figure()

# Zone bands
fig.add_vrect(x0=0.5, x1=3.5, fillcolor="#EFF6FF", opacity=0.55, line_width=0, annotation_text="Primacy (1–3)")
fig.add_vrect(x0=3.5, x1=7.5, fillcolor="#FEF2F2", opacity=0.55, line_width=0, annotation_text="Middle Trough (4–7)")
fig.add_vrect(x0=7.5, x1=10.5, fillcolor="#ECFDF5", opacity=0.55, line_width=0, annotation_text="Recency (8–10)")

if show_quadratic:
    fig.add_trace(
        go.Scatter(
            x=trend_df["position"],
            y=trend_df["trend_accuracy_pct"],
            mode="lines",
            name=f"Quadratic U-Curve (R² = {summary.quadratic_r2:.3f})",
            line=dict(color=PALETTE["slate_500"], width=2, dash="dash"),
        )
    )

fig.add_hline(
    y=summary.average_accuracy_pct,
    line_dash="dot",
    line_color=PALETTE["amber"],
    annotation_text=f"Mean: {summary.average_accuracy_pct:.1f}%",
    annotation_position="bottom right",
)

error_y_cfg = (
    dict(
        type="data",
        symmetric=False,
        array=(ci_df["ci_upper_pct"] - ci_df["accuracy_pct"]).tolist(),
        arrayminus=(ci_df["accuracy_pct"] - ci_df["ci_lower_pct"]).tolist(),
        color="#94A3B8",
        thickness=1.6,
        width=5,
    )
    if show_ci
    else None
)

marker_colors = [
    PALETTE["emerald"] if p == summary.best_position
    else (PALETTE["crimson"] if p == summary.worst_position else PALETTE["primary"])
    for p in ci_df["position"]
]

fig.add_trace(
    go.Scatter(
        x=ci_df["position"],
        y=ci_df["accuracy_pct"],
        mode="lines+markers+text",
        name="Observed Position Accuracy",
        text=[f"{v:.0f}%" for v in ci_df["accuracy_pct"]],
        textposition="top center",
        line=dict(color=PALETTE["primary"], width=3),
        marker=dict(size=11, color=marker_colors, line=dict(width=1.5, color="#FFFFFF")),
        error_y=error_y_cfg,
        customdata=list(zip(ci_df["zone"], ci_df["ci_label"])),
        hovertemplate=(
            "<b>Position %{x}</b> (%{customdata[0]})<br>"
            "Accuracy: %{y:.1f}%<br>"
            "95% CI: %{customdata[1]}<extra></extra>"
        ),
    )
)

# Highlight best and worst with explicit annotations
fig.add_annotation(
    x=summary.best_position,
    y=summary.best_accuracy_pct,
    text=f"Highest: {summary.best_accuracy_pct:.0f}% (Pos {summary.best_position})",
    showarrow=True,
    arrowhead=2,
    ay=-38,
    bgcolor=PALETTE["emerald_light"],
    bordercolor=PALETTE["emerald"],
    font=dict(color="#065F46", size=11),
)
fig.add_annotation(
    x=summary.worst_position,
    y=summary.worst_accuracy_pct,
    text=f"Lowest: {summary.worst_accuracy_pct:.0f}% (Pos {summary.worst_position})",
    showarrow=True,
    arrowhead=2,
    ay=40,
    bgcolor=PALETTE["crimson_light"],
    bordercolor=PALETTE["crimson"],
    font=dict(color="#991B1B", size=11),
)

fig.update_xaxes(title_text="Gold Chunk Position (1 = Start of Context, 10 = End of Context)", dtick=1, range=[0.5, 10.5])
fig.update_yaxes(title_text="Accuracy (%)", range=[48, 102])
style_plotly_figure(fig, height=450)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Position-Level Accuracy & 95% Confidence Intervals")
display_df = ci_df[
    ["position", "zone", "correct", "n", "accuracy_pct", "ci_lower_pct", "ci_upper_pct", "moe_pct"]
].copy()
display_df.columns = [
    "Position",
    "Context Zone",
    "Correct (of 100)",
    "Questions (n)",
    "Accuracy (%)",
    "95% CI Lower (%)",
    "95% CI Upper (%)",
    "Margin of Error (±pp)",
]
st.dataframe(
    display_df.style.format(
        {
            "Accuracy (%)": "{:.1f}%",
            "95% CI Lower (%)": "{:.1f}%",
            "95% CI Upper (%)": "{:.1f}%",
            "Margin of Error (±pp)": "±{:.1f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

a, b, c_coef = summary.quadratic_coeffs
st.markdown(
    f"""
    <div class="research-card">
        <h4 style="margin-top:0;">Why Does Accuracy Follow a U-Shaped Curve?</h4>
        <p style="color:#334155;font-size:0.93rem;line-height:1.58;">
            Fitting a degree-2 polynomial to the 10 positions yields
            <code>Accuracy(%) = {a:.2f}x² + ({b:.2f})x + {c_coef:.2f}</code> with
            <strong>R² = {summary.quadratic_r2:.3f}</strong>, confirming a strong positive quadratic curvature
            (<code>a = +{a:.2f} &gt; 0</code>):
        </p>
        <ul style="color:#334155;font-size:0.93rem;line-height:1.58;">
            <li><strong>Primacy Advantage (Positions 1–3, mean {summary.primacy_avg_pct:.1f}%):</strong>
            Early tokens sit right after the system/task framing and receive dense attention sink weight.</li>
            <li><strong>Middle Trough (Positions 4–7, mean {summary.middle_avg_pct:.1f}%):</strong>
            Surrounded by distractor chunks on both sides, middle slots suffer interference and attention dilution,
            dropping to {summary.worst_accuracy_pct:.0f}% at Position {summary.worst_position}.</li>
            <li><strong>Recency Recovery (Positions 8–10, mean {summary.recency_avg_pct:.1f}%):</strong>
            Trailing chunks lie immediately before the user question and generation step, recovering to {ci_df.loc[ci_df['position']==10, 'accuracy_pct'].iloc[0]:.0f}% at Position 10.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)
