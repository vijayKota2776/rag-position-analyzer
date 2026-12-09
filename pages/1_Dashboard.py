"""Page 1: Executive Dashboard."""

import plotly.graph_objects as go
import streamlit as st

from src.analysis import (
    compute_mitigation_comparison,
    compute_position_summary,
    compute_quadratic_trend_series,
)
from src.cost_calculator import compute_variant_costs
from src.data import (
    CASE_STUDY_TITLE,
    DEFAULT_INPUT_TOKEN_PRICE_INR_PER_M,
    DEFAULT_MONTHLY_QUESTIONS,
    PRODUCTION_QUESTION_COUNT,
    QUESTIONS_PER_POSITION,
    get_position_accuracy_df,
)
from src.ui_theme import PALETTE, apply_research_theme, render_kpi_card, style_plotly_figure

st.set_page_config(page_title="Dashboard | RAG Position Analyzer", page_icon="📊", layout="wide")

apply_research_theme(
    page_title="Executive Dashboard",
    page_subtitle="High-level synthesis of context-position sensitivity, mitigation impact, and token economics.",
)

pos_df = get_position_accuracy_df()
summary = compute_position_summary(pos_df)
trend_df = compute_quadratic_trend_series(pos_df)
mit_df = compute_mitigation_comparison()
cost_df = compute_variant_costs()

best_mit = mit_df.loc[mit_df["accuracy"].idxmax()]
baseline_mit = mit_df.loc[mit_df["variant"] == "V0"].iloc[0]
best_cost = cost_df.loc[cost_df["variant"] == best_mit["variant"]].iloc[0]
base_cost = cost_df.loc[cost_df["variant"] == "V0"].iloc[0]

st.markdown(
    f"""
    <div class="case-study-banner">
        <strong>Project Overview:</strong> {CASE_STUDY_TITLE}.
        This study evaluates how shifting the single relevant ("gold") document chunk across 10 prompt positions
        impacts answer accuracy (n={QUESTIONS_PER_POSITION} questions/position), and benchmarks four production
        mitigation strategies across n={PRODUCTION_QUESTION_COUNT:,} production queries.
    </div>
    """,
    unsafe_allow_html=True,
)

# Key Metrics Row
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        label="All-Position Mean Accuracy",
        value=f"{summary.average_accuracy_pct:.1f}%",
        delta_text=f"Range: {summary.worst_accuracy_pct:.0f}% (Pos {summary.worst_position}) – {summary.best_accuracy_pct:.0f}% (Pos {summary.best_position})",
        delta_color=PALETTE["slate_500"],
        tooltip="Mean accuracy across positions 1 to 10 in Dataset A.",
    )
with c2:
    render_kpi_card(
        label="Lost-in-the-Middle Drop",
        value=f"-{summary.accuracy_gap_pct_points:.1f} pp",
        delta_text=f"Middle avg {summary.middle_avg_pct:.1f}% vs Primacy {summary.primacy_avg_pct:.1f}%",
        delta_color=PALETTE["crimson"],
        tooltip="Accuracy drop from best slot (Position 1) to worst slot (Position 6).",
    )
with c3:
    render_kpi_card(
        label=f"Top Mitigation ({best_mit['variant']})",
        value=f"{best_mit['accuracy_pct']:.0f}%",
        delta_text=f"+{best_mit['pp_improvement']:.0f} pp (+{best_mit['relative_improvement_pct']:.1f}% rel.) vs V0",
        delta_color=PALETTE["emerald"],
        tooltip=str(best_mit["description"]),
    )
with c4:
    render_kpi_card(
        label=f"Monthly Token Cost ({best_mit['variant']})",
        value=f"₹{best_cost['monthly_cost_inr']:,.0f}",
        delta_text=(
            f"Saves ₹{best_cost['monthly_savings_vs_v0_inr']:,.0f}/mo vs V0 (₹{base_cost['monthly_cost_inr']:,.0f})"
        ),
        delta_color=PALETTE["primary"],
        tooltip=(
            f"Input token cost at {DEFAULT_MONTHLY_QUESTIONS:,} queries/mo and "
            f"₹{DEFAULT_INPUT_TOKEN_PRICE_INR_PER_M:.0f}/M tokens."
        ),
    )

# Charts Row
left_col, right_col = st.columns((1.25, 1.0))

with left_col:
    st.subheader("Position Accuracy Curve (Dataset A)")
    fig_pos = go.Figure()
    fig_pos.add_vrect(
        x0=3.5, x1=7.5, fillcolor="#FEF2F2", opacity=0.65, line_width=0,
        annotation_text="Lost-in-the-Middle Zone (Pos 4–7)", annotation_position="top left",
    )
    fig_pos.add_trace(
        go.Scatter(
            x=trend_df["position"],
            y=trend_df["trend_accuracy_pct"],
            mode="lines",
            name=f"U-Shaped Fit (R²={summary.quadratic_r2:.2f})",
            line=dict(color=PALETTE["slate_500"], width=2, dash="dash"),
        )
    )
    fig_pos.add_trace(
        go.Scatter(
            x=pos_df["position"],
            y=pos_df["accuracy_pct"],
            mode="lines+markers+text",
            name="Observed Accuracy (%)",
            text=[f"{v:.0f}%" for v in pos_df["accuracy_pct"]],
            textposition="top center",
            line=dict(color=PALETTE["primary"], width=3),
            marker=dict(
                size=10,
                color=[
                    PALETTE["emerald"] if p == summary.best_position
                    else (PALETTE["crimson"] if p == summary.worst_position else PALETTE["primary"])
                    for p in pos_df["position"]
                ],
            ),
        )
    )
    fig_pos.update_xaxes(title_text="Gold Chunk Position in 10-Chunk Prompt", dtick=1, range=[0.6, 10.4])
    fig_pos.update_yaxes(title_text="Answer Accuracy (%)", range=[55, 96])
    style_plotly_figure(fig_pos, height=390)
    st.plotly_chart(fig_pos, use_container_width=True)

with right_col:
    st.subheader("Monthly Input Token Expenditure (V0–V3)")
    bar_colors = [
        PALETTE["emerald"] if v == best_mit["variant"] else (
            PALETTE["slate_500"] if v == "V0" else PALETTE["primary"]
        )
        for v in cost_df["variant"]
    ]
    fig_cost = go.Figure(
        data=[
            go.Bar(
                x=cost_df["variant"],
                y=cost_df["monthly_cost_inr"],
                marker_color=bar_colors,
                text=[
                    f"₹{c:,.0f}<br>({acc:.0f}% acc)"
                    for c, acc in zip(cost_df["monthly_cost_inr"], cost_df["accuracy_pct"])
                ],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Monthly Cost: ₹%{y:,.0f}<extra></extra>",
            )
        ]
    )
    fig_cost.update_xaxes(title_text="Mitigation Variant")
    fig_cost.update_yaxes(title_text="Monthly Input Cost (INR)", range=[0, max(cost_df["monthly_cost_inr"]) * 1.25])
    style_plotly_figure(fig_cost, height=390)
    st.plotly_chart(fig_cost, use_container_width=True)

# Best Mitigation & Lost-in-the-Middle Explanation
col_exp, col_mit = st.columns(2)
with col_exp:
    st.markdown(
        f"""
        <div class="research-card">
            <h4 style="margin-top:0;">What is the Lost-in-the-Middle Effect?</h4>
            <p style="color:#334155;font-size:0.93rem;line-height:1.55;">
                Large language models do not attend uniformly across long context windows. When relevant
                evidence ("gold chunk") sits at the very <strong>beginning</strong> (primacy zone, Pos 1–3,
                mean <strong>{summary.primacy_avg_pct:.1f}%</strong>) or very <strong>end</strong>
                (recency zone, Pos 8–10, mean <strong>{summary.recency_avg_pct:.1f}%</strong>), models
                retrieve and use it reliably. When the same fact is buried in the <strong>middle</strong>
                (Pos 4–7, mean <strong>{summary.middle_avg_pct:.1f}%</strong>), accuracy plunges into a
                pronounced U-shaped trough—bottoming out at <strong>{summary.worst_accuracy_pct:.0f}%</strong>
                at Position {summary.worst_position}.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_mit:
    st.markdown(
        f"""
        <div class="research-card">
            <h4 style="margin-top:0;">Best-Performing Mitigation: {best_mit['variant']} — {best_mit['name']}</h4>
            <p style="color:#334155;font-size:0.93rem;line-height:1.55;">
                <strong>{best_mit['description']}</strong> achieves the highest production accuracy
                (<strong>{best_mit['accuracy_pct']:.0f}%</strong> across {PRODUCTION_QUESTION_COUNT:,} queries,
                up <strong>+{best_mit['pp_improvement']:.0f} pp</strong> from V0's {baseline_mit['accuracy_pct']:.0f}%)
                while slashing prompt input tokens by <strong>{best_mit['token_reduction_pct']:.1f}%</strong>
                ({int(best_mit['prompt_tokens']):,} vs {int(baseline_mit['prompt_tokens']):,} tokens).
                At {DEFAULT_MONTHLY_QUESTIONS:,} queries/month, this cuts input expenditure from
                <strong>₹{base_cost['monthly_cost_inr']:,.0f}</strong> to
                <strong>₹{best_cost['monthly_cost_inr']:,.0f}</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
