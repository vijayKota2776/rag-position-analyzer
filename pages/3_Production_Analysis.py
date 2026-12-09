"""Page 3: Production Accuracy Calculator."""

import plotly.graph_objects as go
import streamlit as st

from src.analysis import compute_production_expected_accuracy
from src.data import DEFAULT_PRODUCTION_POSITION_GROUPS, PositionGroupWeight
from src.ui_theme import PALETTE, apply_research_theme, render_kpi_card, style_plotly_figure

st.set_page_config(page_title="Production Accuracy | RAG Position Analyzer", page_icon="🎯", layout="wide")

apply_research_theme(
    page_title="Production Accuracy Calculator",
    page_subtitle="Deriving expected production accuracy by weighting controlled position accuracies with real retriever rank probabilities.",
)

with st.expander("Adjust Retriever Position Probabilities (Defaults Match Case Study)", expanded=False):
    st.caption(
        "Default probabilities reflect the CO5 production retriever distribution: "
        "Position 1 (45%), Positions 2–3 (25%), Positions 4–7 (20%), Positions 8–10 (10%)."
    )
    w_cols = st.columns(4)
    p1 = w_cols[0].number_input("Position 1 (%)", min_value=0.0, max_value=100.0, value=45.0, step=1.0)
    p23 = w_cols[1].number_input("Positions 2–3 (%)", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
    p47 = w_cols[2].number_input("Positions 4–7 (%)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
    p810 = w_cols[3].number_input("Positions 8–10 (%)", min_value=0.0, max_value=100.0, value=10.0, step=1.0)

total_input_pct = p1 + p23 + p47 + p810
if abs(total_input_pct - 100.0) > 1e-6:
    st.warning(
        f"Group probabilities currently sum to {total_input_pct:.1f}% (expected 100.0%). "
        "Values are normalized below for weighted calculation."
    )
    norm = total_input_pct if total_input_pct > 0 else 1.0
else:
    norm = 100.0

custom_groups = [
    PositionGroupWeight("Position 1", (1,), p1 / norm),
    PositionGroupWeight("Positions 2–3", (2, 3), p23 / norm),
    PositionGroupWeight("Positions 4–7", (4, 5, 6, 7), p47 / norm),
    PositionGroupWeight("Positions 8–10", (8, 9, 10), p810 / norm),
]

res = compute_production_expected_accuracy(group_weights=custom_groups)
breakdown_df = res["breakdown_df"]

c1, c2, c3 = st.columns(3)
with c1:
    render_kpi_card(
        label="Weighted Expected Accuracy",
        value=f"{res['expected_accuracy_pct']:.1f}%",
        delta_text=f"Exact derived sum: {res['expected_accuracy_pct']:.2f}%",
        delta_color=PALETTE["primary"],
        tooltip="Computed dynamically via Expected Accuracy = Σ (Group Probability × Group Average Accuracy).",
    )
with c2:
    render_kpi_card(
        label="V0 Measured Production Accuracy",
        value=f"{res['v0_measured_accuracy_pct']:.1f}%",
        delta_text=f"{res['gap_vs_v0_pp']:+.2f} pp vs weighted expectation",
        delta_color=PALETTE["amber"],
        tooltip="Measured accuracy across 1,000 live production questions using V0 baseline.",
    )
with c3:
    render_kpi_card(
        label="All-Position Uniform Average",
        value=f"{res['uniform_average_accuracy_pct']:.1f}%",
        delta_text=f"{res['gap_vs_uniform_pp']:+.2f} pp below weighted expectation",
        delta_color=PALETTE["slate_500"],
        tooltip="Unweighted arithmetic mean across all 10 positions (10% weight per slot).",
    )

st.latex(r"\text{Expected Accuracy} = \sum_{g} \left( P(\text{Group}_g) \times \overline{\text{Accuracy}}_g \right)")

left, right = st.columns((1.15, 1.0))

with left:
    st.subheader("Group Breakdown Table")
    tbl = breakdown_df[
        ["group", "positions", "probability_pct", "group_avg_accuracy_pct", "weighted_contribution_pct"]
    ].copy()
    tbl.columns = [
        "Position Group",
        "Slots",
        "Production Probability (%)",
        "Group Avg Accuracy (%)",
        "Weighted Contribution (%)",
    ]
    st.dataframe(
        tbl.style.format(
            {
                "Production Probability (%)": "{:.1f}%",
                "Group Avg Accuracy (%)": "{:.2f}%",
                "Weighted Contribution (%)": "{:.2f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

with right:
    st.subheader("Benchmark Comparison")
    comp_labels = [
        "Uniform Mean\n(All 10 Positions)",
        "V0 Measured\n(1,000 Prod. Queries)",
        "Weighted Expected\n(Position Model)",
    ]
    comp_vals = [
        res["uniform_average_accuracy_pct"],
        res["v0_measured_accuracy_pct"],
        res["expected_accuracy_pct"],
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=comp_labels,
                y=comp_vals,
                marker_color=[PALETTE["slate_500"], PALETTE["amber"], PALETTE["primary"]],
                text=[f"{v:.2f}%" for v in comp_vals],
                textposition="outside",
            )
        ]
    )
    fig.update_yaxes(title_text="Accuracy (%)", range=[65, 90])
    style_plotly_figure(fig, height=340)
    st.plotly_chart(fig, use_container_width=True)

st.markdown(
    f"""
    <div class="research-card">
        <h4 style="margin-top:0;">Why Do These Three Accuracy Estimates Differ?</h4>
        <ul style="color:#334155;font-size:0.93rem;line-height:1.6;">
            <li><strong>Weighted Expected ({res['expected_accuracy_pct']:.1f}%) vs. Uniform Average ({res['uniform_average_accuracy_pct']:.1f}%):</strong>
            The uniform average assumes a gold chunk is equally likely to appear at every slot (10% each).
            In production, dense/hybrid retrievers front-load relevant chunks—70% of gold chunks land in Positions 1–3—lifting
            the weighted expectation by <strong>{res['gap_vs_uniform_pp']:+.1f} percentage points</strong> above the uniform mean.
            <em>(Note: Depending on group-level rounding conventions in summary case-study notes, ~81.1%–81.8% is reported as the weighted benchmark.)</em></li>
            <li><strong>V0 Measured ({res['v0_measured_accuracy_pct']:.1f}%) vs. Weighted Expected ({res['expected_accuracy_pct']:.1f}%):</strong>
            Controlled Dataset A guarantees that a single gold chunk is always present within the top 10 slots. Real-world
            production queries (V0, n=1,000) suffer an additional ~2.1 pp penalty from multi-hop queries needing multiple chunks,
            harder distractor overlap, ambiguous user phrasing, and occasional retrieval misses outside the top 10.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)
