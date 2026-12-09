"""RAG Position Analyzer — Main Entry Point."""

import streamlit as st

from src.analysis import compute_mitigation_comparison, compute_position_summary
from src.cost_calculator import compute_variant_costs
from src.data import CASE_STUDY_TITLE, DEFAULT_MONTHLY_QUESTIONS, QUESTIONS_PER_POSITION
from src.ui_theme import PALETTE, apply_research_theme, render_kpi_card

st.set_page_config(
    page_title="RAG Position Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_research_theme(
    page_title="RAG Position Analyzer",
    page_subtitle=(
        "Investigating the Lost-in-the-Middle Effect, Production Mitigation Strategies, "
        "Statistical Confidence, and Token Economics in Retrieval-Augmented Generation"
    ),
)

st.markdown(
    f"""
    <div class="case-study-banner">
        <strong>Case Study Basis:</strong> {CASE_STUDY_TITLE}<br/>
        <span style="color:#64748B;">
            Offline-ready analytical suite powered strictly by experimental case-study datasets
            (100 questions/position across 10 slots; 1,000 production queries across V0–V3).
            Optional live LLM evaluation is available without requiring keys for core research workflows.
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

summary = compute_position_summary()
mitigations = compute_mitigation_comparison().set_index("variant")
costs = compute_variant_costs().set_index("variant")

v0 = mitigations.loc["V0"]
v3 = mitigations.loc["V3"]
v3_cost = costs.loc["V3"]
v0_cost = costs.loc["V0"]

col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi_card(
        label="Mean Position Accuracy",
        value=f"{summary.average_accuracy_pct:.1f}%",
        delta_text=f"Across 10 positions (n={QUESTIONS_PER_POSITION}/pos)",
        delta_color=PALETTE["slate_500"],
        tooltip="Arithmetic mean across positions 1 through 10 in Dataset A.",
    )
with col2:
    render_kpi_card(
        label="Best vs Worst Gap",
        value=f"{summary.accuracy_gap_pct_points:.1f} pp",
        delta_text=f"Pos {summary.best_position} ({summary.best_accuracy_pct:.0f}%) vs Pos {summary.worst_position} ({summary.worst_accuracy_pct:.0f}%)",
        delta_color=PALETTE["crimson"],
        tooltip="Difference between peak primacy accuracy and deepest middle-slot trough.",
    )
with col3:
    render_kpi_card(
        label="Recommended Strategy (V3)",
        value=f"{v3['accuracy_pct']:.0f}%",
        delta_text=f"+{v3['pp_improvement']:.0f} pp vs V0 ({v0['accuracy_pct']:.0f}%)",
        delta_color=PALETTE["emerald"],
        tooltip="Rerank top 4 chunks + quote supporting sentence before answering.",
    )
with col4:
    render_kpi_card(
        label="Monthly Input Cost (V3)",
        value=f"₹{v3_cost['monthly_cost_inr']:,.0f}",
        delta_text=(
            f"Saves ₹{v3_cost['monthly_savings_vs_v0_inr']:,.0f}/mo "
            f"({v3['token_reduction_pct']:.1f}% fewer tokens)"
        ),
        delta_color=PALETTE["primary"],
        tooltip=f"Estimated at {DEFAULT_MONTHLY_QUESTIONS:,} queries/month and ₹30/M input tokens vs ₹{v0_cost['monthly_cost_inr']:,.0f} for V0.",
    )

st.subheader("Research Modules")
nav_cols_1 = st.columns(3)
with nav_cols_1[0]:
    st.markdown(
        "<div class='research-card'><strong>1. Executive Dashboard</strong><br/>"
        "<span style='color:#475569;font-size:0.88rem;'>Overview, U-shaped curve, top mitigation, and monthly token expenditure.</span></div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_Dashboard.py", label="Open Dashboard →")
with nav_cols_1[1]:
    st.markdown(
        "<div class='research-card'><strong>2. Position Analysis</strong><br/>"
        "<span style='color:#475569;font-size:0.88rem;'>All 10 positions, U-curve fit, best/worst gap, and 95% confidence bounds.</span></div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Position_Analysis.py", label="Open Position Analysis →")
with nav_cols_1[2]:
    st.markdown(
        "<div class='research-card'><strong>3. Production Accuracy</strong><br/>"
        "<span style='color:#475569;font-size:0.88rem;'>Weighted expected accuracy vs V0 measured accuracy and uniform mean.</span></div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/3_Production_Analysis.py", label="Open Production Analysis →")

nav_cols_2 = st.columns(3)
with nav_cols_2[0]:
    st.markdown(
        "<div class='research-card'><strong>4. Mitigation Comparison</strong><br/>"
        "<span style='color:#475569;font-size:0.88rem;'>Compare V0, V1, V2, and V3 across accuracy gains and token savings.</span></div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/4_Mitigation_Comparison.py", label="Open Mitigation Comparison →")
with nav_cols_2[1]:
    st.markdown(
        "<div class='research-card'><strong>5. Token Cost Calculator</strong><br/>"
        "<span style='color:#475569;font-size:0.88rem;'>Interactive volume, pricing, and prompt-length sensitivity model in INR.</span></div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/5_Token_Cost.py", label="Open Token Cost Calculator →")
with nav_cols_2[2]:
    st.markdown(
        "<div class='research-card'><strong>6. Statistical Analysis</strong><br/>"
        "<span style='color:#475569;font-size:0.88rem;'>95% Wald & Wilson CIs, pairwise contrasts, and paired-design caveats.</span></div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/6_Statistical_Analysis.py", label="Open Statistical Analysis →")

nav_cols_3 = st.columns(3)
with nav_cols_3[0]:
    st.markdown(
        "<div class='research-card'><strong>7. Methodology & Findings</strong><br/>"
        "<span style='color:#475569;font-size:0.88rem;'>RAG mechanics, attention bias theory, limitations, and V3 recommendation.</span></div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/7_Methodology.py", label="Open Methodology & Findings →")
with nav_cols_3[1]:
    st.markdown(
        "<div class='research-card'><strong>8. Experiment Simulator</strong><br/>"
        "<span style='color:#475569;font-size:0.88rem;'>Interactive 10-chunk gold/distractor placement and historical accuracy preview.</span></div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/8_Experiment_Simulator.py", label="Open Experiment Simulator →")
with nav_cols_3[2]:
    st.markdown(
        "<div class='research-card'><strong>9. Live RAG Lab (Optional)</strong><br/>"
        "<span style='color:#475569;font-size:0.88rem;'>Test real LLMs with Kutch salt-worker documents using your own API key.</span></div>",
        unsafe_allow_html=True,
    )
    st.page_link("pages/9_Live_RAG_Lab.py", label="Open Live RAG Lab →")
