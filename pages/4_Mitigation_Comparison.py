"""Page 4: Mitigation Comparison."""

import plotly.graph_objects as go
import streamlit as st

from src.analysis import compute_mitigation_comparison
from src.data import PRODUCTION_QUESTION_COUNT
from src.ui_theme import PALETTE, apply_research_theme, render_kpi_card, style_plotly_figure

st.set_page_config(page_title="Mitigation Comparison | RAG Position Analyzer", page_icon="⚖️", layout="wide")

apply_research_theme(
    page_title="Mitigation Strategy Comparison (V0–V3)",
    page_subtitle=f"Evaluating accuracy gains, relative improvements, and token efficiency across n={PRODUCTION_QUESTION_COUNT:,} production queries.",
)

df = compute_mitigation_comparison()
by_var = df.set_index("variant")
v3 = by_var.loc["V3"]
v1 = by_var.loc["V1"]
v2 = by_var.loc["V2"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        label="Best Accuracy (V3)",
        value=f"{v3['accuracy_pct']:.0f}%",
        delta_text=f"+{v3['pp_improvement']:.0f} pp (+{v3['relative_improvement_pct']:.2f}% rel.) vs V0",
        delta_color=PALETTE["emerald"],
    )
with c2:
    render_kpi_card(
        label="Max Token Reduction (V1)",
        value=f"{v1['token_reduction_pct']:.1f}%",
        delta_text=f"{int(v1['prompt_tokens']):,} tokens vs 6,000 in V0",
        delta_color=PALETTE["primary"],
    )
with c3:
    render_kpi_card(
        label="V3 Token Reduction",
        value=f"{v3['token_reduction_pct']:.1f}%",
        delta_text=f"{int(v3['prompt_tokens']):,} tokens (+150 vs V1 for quoting)",
        delta_color=PALETTE["primary"],
    )
with c4:
    render_kpi_card(
        label="Reorder Only Gain (V2)",
        value=f"+{v2['pp_improvement']:.0f} pp",
        delta_text="0.0% token savings (remains 6,000 tokens)",
        delta_color=PALETTE["amber"],
    )

st.subheader("Mitigation Metrics Table")
table_df = df[
    [
        "variant",
        "description",
        "chunks_kept",
        "accuracy_pct",
        "pp_improvement",
        "relative_improvement_pct",
        "prompt_tokens",
        "token_reduction_pct",
    ]
].copy()
table_df.columns = [
    "Variant",
    "Strategy Description",
    "Chunks Kept",
    "Accuracy (%)",
    "Gain vs V0 (pp)",
    "Relative Gain (%)",
    "Prompt Tokens",
    "Token Reduction (%)",
]
st.dataframe(
    table_df.style.format(
        {
            "Accuracy (%)": "{:.1f}%",
            "Gain vs V0 (pp)": "{:+.1f} pp",
            "Relative Gain (%)": "{:+.2f}%",
            "Prompt Tokens": "{:,.0f}",
            "Token Reduction (%)": "{:.1f}%",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Accuracy vs. Prompt Token Footprint")
    colors = [
        PALETTE["slate_500"],
        PALETTE["primary"],
        PALETTE["amber"],
        PALETTE["emerald"],
    ]
    fig_pareto = go.Figure(
        data=[
            go.Scatter(
                x=df["prompt_tokens"],
                y=df["accuracy_pct"],
                mode="markers+text",
                text=[f"{v} ({a:.0f}%)" for v, a in zip(df["variant"], df["accuracy_pct"])],
                textposition="top center",
                marker=dict(size=16, color=colors, line=dict(width=2, color="#FFFFFF")),
                customdata=df["description"],
                hovertemplate=(
                    "<b>%{text}</b><br>%{customdata}<br>"
                    "Prompt Tokens: %{x:,}<br>Accuracy: %{y:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    fig_pareto.add_annotation(
        x=v3["prompt_tokens"],
        y=v3["accuracy_pct"],
        text="Pareto Optimal (V3)",
        showarrow=True,
        arrowhead=2,
        ax=45,
        ay=30,
        bgcolor=PALETTE["emerald_light"],
        bordercolor=PALETTE["emerald"],
        font=dict(color="#065F46", size=11),
    )
    fig_pareto.update_xaxes(title_text="Average Prompt Tokens per Query (Lower is Cheaper)", range=[1800, 6800])
    fig_pareto.update_yaxes(title_text="Production Accuracy (%)", range=[76, 89])
    style_plotly_figure(fig_pareto, height=400)
    st.plotly_chart(fig_pareto, use_container_width=True)

with col_right:
    st.subheader("Accuracy Gain vs. Token Reduction (%)")
    fig_bars = go.Figure()
    fig_bars.add_trace(
        go.Bar(
            name="Relative Accuracy Improvement vs V0 (%)",
            x=df["variant"],
            y=df["relative_improvement_pct"],
            marker_color=PALETTE["emerald"],
            text=[f"{v:+.2f}%" for v in df["relative_improvement_pct"]],
            textposition="outside",
        )
    )
    fig_bars.add_trace(
        go.Bar(
            name="Input Token Reduction vs V0 (%)",
            x=df["variant"],
            y=df["token_reduction_pct"],
            marker_color=PALETTE["primary"],
            text=[f"{v:.1f}%" for v in df["token_reduction_pct"]],
            textposition="outside",
        )
    )
    fig_bars.update_layout(barmode="group")
    fig_bars.update_xaxes(title_text="Variant")
    fig_bars.update_yaxes(title_text="Percentage (%)", range=[0, 72])
    style_plotly_figure(fig_bars, height=400)
    st.plotly_chart(fig_bars, use_container_width=True)

st.subheader("Strategy Analysis: Advantages & Trade-Offs")
card_cols = st.columns(2)
for idx, row in df.iterrows():
    pros_html = "".join(f"<li>{p}</li>" for p in row["pros"])
    cons_html = "".join(f"<li>{c}</li>" for c in row["cons"])
    badge_cls = "badge-green" if row["variant"] == "V3" else "badge-blue"
    with card_cols[idx % 2]:
        st.markdown(
            f"""
            <div class="research-card">
                <span class="badge {badge_cls}">{row['variant']} — {row['strategy_type']}</span>
                <h4 style="margin:0.4rem 0 0.25rem 0;">{row['name']} ({row['accuracy_pct']:.0f}% | {int(row['prompt_tokens']):,} tokens)</h4>
                <p style="color:#475569;font-size:0.88rem;margin-bottom:0.5rem;">{row['description']}</p>
                <strong style="color:#065F46;font-size:0.85rem;">Advantages</strong>
                <ul style="color:#334155;font-size:0.86rem;margin-top:0.2rem;">{pros_html}</ul>
                <strong style="color:#991B1B;font-size:0.85rem;">Disadvantages</strong>
                <ul style="color:#334155;font-size:0.86rem;margin-top:0.2rem;margin-bottom:0;">{cons_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
