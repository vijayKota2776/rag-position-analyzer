"""Page 8: Interactive Experiment Simulator."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.simulator import (
    build_prompt_arrangement,
    compare_zone_placements,
    get_simulated_position_estimate,
)
from src.ui_theme import PALETTE, apply_research_theme, render_kpi_card, style_plotly_figure

st.set_page_config(page_title="Experiment Simulator | RAG Position Analyzer", page_icon="🧪", layout="wide")

apply_research_theme(
    page_title="Interactive 10-Chunk Position Simulator",
    page_subtitle="Simulate gold-chunk placement across prompt slots 1–10 and inspect historical Dataset A accuracy estimates.",
)

st.info(
    "**Simulation Basis Disclaimer:** Expected accuracies shown on this page are **historical dataset-based estimates** "
    "derived from Dataset A (n=100 questions/position), **not** newly executed live LLM test results. "
    "To run actual LLM evaluations with your own API key, open **9_Live_RAG_Lab**."
)

ctrl1, ctrl2, ctrl3 = st.columns((1.1, 1.1, 0.9))
with ctrl1:
    preset = st.radio(
        "Quick Placement Preset",
        options=["Custom Position", "Beginning (Pos 1)", "Middle (Pos 6 — Worst)", "End (Pos 10)"],
        horizontal=True,
    )

if preset == "Beginning (Pos 1)":
    default_pos = 1
elif preset == "Middle (Pos 6 — Worst)":
    default_pos = 6
elif preset == "End (Pos 10)":
    default_pos = 10
else:
    default_pos = st.session_state.get("sim_gold_pos", 6)

with ctrl2:
    gold_pos = st.slider(
        "Gold Chunk Position (1–10)",
        min_value=1,
        max_value=10,
        value=default_pos,
        key="sim_gold_pos_slider",
        disabled=(preset != "Custom Position"),
    )
    if preset != "Custom Position":
        gold_pos = default_pos
    st.session_state["sim_gold_pos"] = gold_pos

with ctrl3:
    distractor_order = st.selectbox(
        "Distractor Arrangement",
        options=["relevance_desc", "u_shaped", "relevance_asc"],
        format_func=lambda x: {
            "relevance_desc": "Retriever Order (High → Low)",
            "u_shaped": "U-Shaped Edges (Strongest at Ends)",
            "relevance_asc": "Reverse Order (Low → High)",
        }[x],
    )

estimate = get_simulated_position_estimate(gold_pos)
arranged = build_prompt_arrangement(gold_position=gold_pos, distractor_order=distractor_order)
arranged_df = pd.DataFrame(arranged)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label="Selected Gold Slot",
        value=f"Position {gold_pos}",
        delta_text=estimate["zone"],
        delta_color=PALETTE["primary"],
    )
with k2:
    render_kpi_card(
        label="Historical Estimated Accuracy",
        value=f"{estimate['expected_accuracy_pct']:.0f}%",
        delta_text="Dataset A historical estimate (not live LLM)",
        delta_color=(
            PALETTE["emerald"] if estimate["expected_accuracy_pct"] >= 80
            else (PALETTE["crimson"] if estimate["expected_accuracy_pct"] <= 68 else PALETTE["amber"])
        ),
    )
with k3:
    render_kpi_card(
        label="95% Historical CI",
        value=f"{estimate['ci_lower_pct']:.1f}%–{estimate['ci_upper_pct']:.1f}%",
        delta_text="Based on n=100 questions",
    )
with k4:
    render_kpi_card(
        label="Difference vs. Pos 1 (Best)",
        value=f"{estimate['delta_vs_best_pp']:+.0f} pp",
        delta_text=f"{estimate['delta_vs_worst_pp']:+.0f} pp vs. Pos 6 (Worst)",
        delta_color=PALETTE["crimson"] if estimate["delta_vs_best_pp"] < -10 else PALETTE["slate_500"],
    )

st.subheader("10-Chunk Prompt Context Visualizer")
st.caption("Gold chunk is highlighted in blue/green; surrounding distractor chunks appear in neutral slate.")

slot_cols = st.columns(5)
for idx, chunk in enumerate(arranged):
    col = slot_cols[idx % 5]
    is_gold = bool(chunk["is_gold"])
    border = "#1D4ED8" if is_gold else "#E2E8F0"
    bg = "#EFF6FF" if is_gold else "#FFFFFF"
    badge = (
        "<span class='badge badge-green'>GOLD CHUNK</span>"
        if is_gold
        else f"<span class='badge badge-amber'>Distractor</span>"
    )
    with col:
        st.markdown(
            f"""
            <div style="background:{bg};border:2px solid {border};border-radius:8px;padding:0.65rem;margin-bottom:0.6rem;min-height:142px;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                    <strong>Slot {chunk['position']}</strong>
                    {badge}
                </div>
                <div style="font-size:0.8rem;font-weight:600;color:#0F172A;margin-bottom:0.25rem;">
                    {chunk['title'][:46]}{'...' if len(chunk['title']) > 46 else ''}
                </div>
                <div style="font-size:0.74rem;color:#475569;">
                    Score: {chunk['relevance_score']:.2f} | Hist. Slot Acc: {chunk['historical_pos_accuracy_pct']:.0f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with st.expander("Inspect Full Prompt Text Order (10 Chunks)", expanded=False):
    st.dataframe(
        arranged_df[
            ["position", "zone", "role", "chunk_id", "title", "relevance_score", "historical_pos_accuracy_pct"]
        ].rename(
            columns={
                "position": "Slot",
                "zone": "Zone",
                "role": "Role",
                "chunk_id": "ID",
                "title": "Chunk Title",
                "relevance_score": "Retriever Score",
                "historical_pos_accuracy_pct": "Historical Slot Accuracy (%)",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

st.subheader("Beginning vs. Middle vs. End Placement Comparison")
zone_df = compare_zone_placements()
left, right = st.columns((1.05, 1.0))

with left:
    fig = go.Figure(
        data=[
            go.Bar(
                x=zone_df["placement"],
                y=zone_df["historical_accuracy_pct"],
                marker_color=[PALETTE["emerald"], PALETTE["crimson"], PALETTE["primary"]],
                text=[f"{v:.0f}%" for v in zone_df["historical_accuracy_pct"]],
                textposition="outside",
            )
        ]
    )
    fig.update_yaxes(title_text="Historical Dataset Accuracy (%)", range=[50, 98])
    style_plotly_figure(fig, height=340)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.dataframe(
        zone_df.rename(
            columns={
                "placement": "Placement Regime",
                "position": "Slot",
                "zone": "Zone",
                "historical_accuracy_pct": "Historical Accuracy (%)",
                "ci_95": "95% CI",
                "delta_vs_best_pp": "Gap vs. Best (pp)",
                "relative_to_pos1_pct": "% of Peak Performance",
            }
        ).style.format(
            {
                "Historical Accuracy (%)": "{:.1f}%",
                "Gap vs. Best (pp)": "{:+.1f}",
                "% of Peak Performance": "{:.1f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.info("To test with a real LLM and your own API key, select **9 Live RAG Lab** in the left sidebar.")
