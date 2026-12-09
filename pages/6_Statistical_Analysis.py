"""Page 6: Statistical Analysis."""

import plotly.graph_objects as go
import streamlit as st

from src.data import QUESTIONS_PER_POSITION
from src.statistics import (
    compare_two_positions_independent,
    compute_position_confidence_intervals,
    mcnemar_paired_sensitivity,
)
from src.ui_theme import PALETTE, apply_research_theme, render_kpi_card, style_plotly_figure

st.set_page_config(page_title="Statistical Analysis | RAG Position Analyzer", page_icon="📐", layout="wide")

apply_research_theme(
    page_title="Statistical Analysis & Confidence Intervals",
    page_subtitle="Sampling uncertainty (n=100 per position), interval interpretation rules, and paired-question design considerations.",
)

ci_df = compute_position_confidence_intervals()
pos6 = ci_df.loc[ci_df["position"] == 6].iloc[0]
comp_5_7 = compare_two_positions_independent(5, 7, ci_df)
comp_1_6 = compare_two_positions_independent(1, 6, ci_df)

st.latex(r"\text{CI}_{95\%} = p \pm 1.96 \times \sqrt{\frac{p(1 - p)}{n}} \quad \text{where } n = 100")

c1, c2, c3 = st.columns(3)
with c1:
    render_kpi_card(
        label="Position 6 (Worst) 95% CI",
        value=f"{pos6['ci_lower_pct']:.1f}% – {pos6['ci_upper_pct']:.1f}%",
        delta_text=f"Observed p = {pos6['accuracy_pct']:.0f}% (±{pos6['moe_pct']:.1f} pp)",
        delta_color=PALETTE["crimson"],
        tooltip="Exact Wald 95% CI at p=0.64, n=100: 54.59% to 73.41%.",
    )
with c2:
    render_kpi_card(
        label="Pos 5 vs Pos 7 Contrast",
        value=f"{comp_5_7['diff_pp']:+.1f} pp",
        delta_text=f"66% ({comp_5_7['ci_a']}) vs 68% ({comp_5_7['ci_b']})",
        delta_color=PALETTE["amber"],
        tooltip="Heavily overlapping intervals; difference is within typical sampling noise.",
    )
with c3:
    render_kpi_card(
        label="Pos 1 vs Pos 6 Contrast",
        value=f"{comp_1_6['diff_pp']:+.1f} pp",
        delta_text=f"88% ({comp_1_6['ci_a']}) vs 64% ({comp_1_6['ci_b']})",
        delta_color=PALETTE["emerald"],
        tooltip="Large 24 pp gap with non-overlapping 95% CIs.",
    )

st.subheader("95% Confidence Intervals Across All 10 Positions")
interval_method = st.radio(
    "Interval Comparison View",
    options=["Wald 95% CI (Case-Study Formula)", "Wald vs. Wilson Score 95% CI"],
    horizontal=True,
)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=ci_df["position"],
        y=ci_df["accuracy_pct"],
        mode="markers+lines",
        name="Observed Accuracy (Wald 95% CI)",
        line=dict(color=PALETTE["primary"], width=2.5),
        marker=dict(size=9, color=PALETTE["primary"]),
        error_y=dict(
            type="data",
            symmetric=False,
            array=(ci_df["ci_upper_pct"] - ci_df["accuracy_pct"]).tolist(),
            arrayminus=(ci_df["accuracy_pct"] - ci_df["ci_lower_pct"]).tolist(),
            color=PALETTE["primary"],
            thickness=1.8,
            width=6,
        ),
    )
)

if interval_method == "Wald vs. Wilson Score 95% CI":
    fig.add_trace(
        go.Scatter(
            x=ci_df["position"] + 0.14,
            y=ci_df["accuracy_pct"],
            mode="markers",
            name="Wilson Score 95% CI",
            marker=dict(size=7, color=PALETTE["emerald"], symbol="diamond"),
            error_y=dict(
                type="data",
                symmetric=False,
                array=(ci_df["wilson_upper_pct"] - ci_df["accuracy_pct"]).tolist(),
                arrayminus=(ci_df["accuracy_pct"] - ci_df["wilson_lower_pct"]).tolist(),
                color=PALETTE["emerald"],
                thickness=1.5,
                width=5,
            ),
        )
    )

fig.update_xaxes(title_text="Gold Chunk Position", dtick=1, range=[0.5, 10.6])
fig.update_yaxes(title_text="Accuracy (%) with 95% CI", range=[48, 100])
style_plotly_figure(fig, height=410)
st.plotly_chart(fig, use_container_width=True)

st.warning(
    "**Methodological Guardrail on Confidence Intervals:** Do **not** claim formal statistical significance "
    "(or lack thereof) solely from whether two confidence intervals overlap or do not overlap. In addition, "
    "because Dataset A evaluates the **same 100 questions** across each position, observations are **paired "
    "(repeated-measures)** rather than independent samples."
)

col_d1, col_d2 = st.columns(2)
with col_d1:
    st.markdown(
        f"""
        <div class="research-card">
            <h4 style="margin-top:0;">Position 5 (66%) vs. Position 7 (68%)</h4>
            <p style="color:#334155;font-size:0.92rem;line-height:1.58;">
                The observed difference is only <strong>2 percentage points</strong> (66% vs. 68%), and their
                95% CIs overlap extensively (<strong>{comp_5_7['ci_a']}</strong> vs. <strong>{comp_5_7['ci_b']}</strong>).
                With <em>n = {QUESTIONS_PER_POSITION}</em> questions per slot, a 2 pp difference corresponds to just
                2 questions flipping outcomes—well within random sampling variation in the flat middle trough.
                Practically and statistically, Positions 5 and 7 belong to the same degraded middle regime.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_d2:
    st.markdown(
        f"""
        <div class="research-card">
            <h4 style="margin-top:0;">Position 1 (88%) vs. Position 6 (64%)</h4>
            <p style="color:#334155;font-size:0.92rem;line-height:1.58;">
                Here the observed gap is <strong>24 percentage points</strong> (88% vs. 64%). Even under a
                conservative independent two-proportion z-test (<em>z = {comp_1_6['independent_z_stat']:.2f},
                p = {comp_1_6['independent_p_value']:.5f}</em>), and across every feasible paired McNemar scenario
                (see below), this difference is large and practically meaningful—representing nearly 1 in 4 questions
                failing simply because the gold chunk moved to the middle.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("Paired-Design Hypothesis Testing (McNemar Sensitivity Explorer)")
st.caption(
    "Because the exact per-question paired outcome matrix (which specific questions were right/wrong at each slot) "
    "is not included in aggregate Dataset A percentages, this tool sweeps all mathematically feasible discordant pair "
    "counts (b, c) using SciPy's exact binomial McNemar test."
)

sel_c1, sel_c2 = st.columns(2)
pos_a = sel_c1.selectbox("Select Position A", options=list(range(1, 11)), index=0)
pos_b = sel_c2.selectbox("Select Position B", options=list(range(1, 11)), index=5)

if pos_a == pos_b:
    st.info("Select two different positions to inspect paired McNemar sensitivity.")
else:
    sens_df = mcnemar_paired_sensitivity(pos_a, pos_b)
    ind_comp = compare_two_positions_independent(pos_a, pos_b)
    st.markdown(
        f"**Contrast Pos {pos_a} ({ind_comp['acc_a_pct']:.0f}%) vs. Pos {pos_b} ({ind_comp['acc_b_pct']:.0f}%):** "
        f"Difference = `{ind_comp['diff_pp']:+.1f} pp` | "
        f"Independent z-test baseline p = `{ind_comp['independent_p_value']:.5f}` | "
        f"Feasible paired scenarios with exact McNemar p < 0.05: "
        f"`{int(sens_df['below_0_05'].sum())} / {len(sens_df)}`"
    )
    st.dataframe(
        sens_df.rename(
            columns={
                "b_a_only_correct": f"b (Pos {pos_a} only ✓)",
                "c_b_only_correct": f"c (Pos {pos_b} only ✓)",
                "discordant_pairs": "Total Discordant (b+c)",
                "both_correct": "Both ✓",
                "both_wrong": "Both ✗",
                "mcnemar_exact_p": "Exact McNemar p-value",
                "below_0_05": "p < 0.05",
            }
        ).style.format({"Exact McNemar p-value": "{:.5f}"}),
        use_container_width=True,
        hide_index=True,
    )
