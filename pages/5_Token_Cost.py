"""Page 5: Token Cost Calculator."""

import plotly.graph_objects as go
import streamlit as st

from src.cost_calculator import compute_variant_costs
from src.data import (
    DEFAULT_INPUT_TOKEN_PRICE_INR_PER_M,
    DEFAULT_MONTHLY_QUESTIONS,
    get_mitigations_df,
)
from src.ui_theme import PALETTE, apply_research_theme, render_kpi_card, style_plotly_figure

st.set_page_config(page_title="Token Cost Calculator | RAG Position Analyzer", page_icon="💰", layout="wide")

apply_research_theme(
    page_title="Token Cost Calculator",
    page_subtitle="Interactive monthly and annual LLM input-token expenditure simulator across V0–V3.",
)

base_mit_df = get_mitigations_df()
default_tokens = dict(zip(base_mit_df["variant"], base_mit_df["prompt_tokens"]))

st.subheader("Cost Parameters")
p_col1, p_col2, p_col3 = st.columns((1.1, 1.1, 0.8))
with p_col1:
    monthly_questions = st.number_input(
        "Monthly Question Volume",
        min_value=100,
        max_value=10_000_000,
        value=DEFAULT_MONTHLY_QUESTIONS,
        step=5_000,
        help="Default case-study volume: 30,000 questions/month.",
    )
with p_col2:
    input_price_inr = st.number_input(
        "Input Token Price (₹ per 1M tokens)",
        min_value=1.0,
        max_value=5000.0,
        value=DEFAULT_INPUT_TOKEN_PRICE_INR_PER_M,
        step=5.0,
        help="Default case-study rate: ₹30 per million input tokens.",
    )
with p_col3:
    st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
    reset_tokens = st.button("Reset Prompt Tokens to Case-Study Defaults", use_container_width=True)

if reset_tokens:
    for var, tok in default_tokens.items():
        st.session_state[f"tok_{var}"] = int(tok)

with st.expander("Customize Average Prompt Tokens per Variant", expanded=False):
    tok_cols = st.columns(4)
    custom_tokens = {}
    for idx, var in enumerate(["V0", "V1", "V2", "V3"]):
        default_val = int(default_tokens[var])
        custom_tokens[var] = tok_cols[idx].number_input(
            f"{var} Prompt Tokens",
            min_value=100,
            max_value=100_000,
            value=st.session_state.get(f"tok_{var}", default_val),
            step=50,
            key=f"tok_{var}",
        )

cost_df = compute_variant_costs(
    monthly_questions=int(monthly_questions),
    price_per_million_inr=float(input_price_inr),
    custom_tokens_override=custom_tokens,
)
by_var = cost_df.set_index("variant")

c1, c2, c3, c4 = st.columns(4)
for col, var in zip([c1, c2, c3, c4], ["V0", "V1", "V2", "V3"]):
    row = by_var.loc[var]
    with col:
        if var == "V0":
            delta = f"Baseline ({int(row['prompt_tokens']):,} tok/query)"
            d_color = PALETTE["slate_500"]
        elif row["monthly_savings_vs_v0_inr"] > 0:
            delta = (
                f"Saves ₹{row['monthly_savings_vs_v0_inr']:,.0f}/mo "
                f"({row['cost_reduction_pct']:.1f}%)"
            )
            d_color = PALETTE["emerald"]
        else:
            delta = f"No savings vs V0 ({int(row['prompt_tokens']):,} tok/query)"
            d_color = PALETTE["amber"]

        render_kpi_card(
            label=f"{var} Monthly Input Cost",
            value=f"₹{row['monthly_cost_inr']:,.0f}",
            delta_text=delta,
            delta_color=d_color,
            tooltip=f"Annual input cost: ₹{row['annual_cost_inr']:,.0f}",
        )

left, right = st.columns((1.1, 1.0))

with left:
    st.subheader("Monthly Input Cost & Savings Comparison")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Monthly Input Cost (₹)",
            x=cost_df["variant"],
            y=cost_df["monthly_cost_inr"],
            marker_color=[
                PALETTE["slate_500"],
                PALETTE["primary"],
                PALETTE["amber"],
                PALETTE["emerald"],
            ],
            text=[f"₹{v:,.0f}" for v in cost_df["monthly_cost_inr"]],
            textposition="outside",
        )
    )
    fig.update_xaxes(title_text="Variant")
    fig.update_yaxes(
        title_text="Monthly Input Token Cost (₹)",
        range=[0, max(cost_df["monthly_cost_inr"].max(), 100) * 1.25],
    )
    style_plotly_figure(fig, height=380)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Annual Savings vs. V0 Baseline")
    fig_sav = go.Figure()
    fig_sav.add_trace(
        go.Bar(
            name="Annual Savings vs V0 (₹)",
            x=cost_df["variant"],
            y=cost_df["annual_savings_vs_v0_inr"],
            marker_color=[
                PALETTE["slate_200"] if s == 0 else PALETTE["emerald"]
                for s in cost_df["annual_savings_vs_v0_inr"]
            ],
            text=[f"₹{v:,.0f}/yr" for v in cost_df["annual_savings_vs_v0_inr"]],
            textposition="outside",
        )
    )
    fig_sav.update_xaxes(title_text="Variant")
    fig_sav.update_yaxes(
        title_text="Annual Input Savings vs V0 (₹)",
        range=[0, max(cost_df["annual_savings_vs_v0_inr"].max(), 100) * 1.25],
    )
    style_plotly_figure(fig_sav, height=380)
    st.plotly_chart(fig_sav, use_container_width=True)

st.subheader("Detailed Cost Breakdown")
tbl = cost_df[
    [
        "variant",
        "accuracy_pct",
        "prompt_tokens",
        "monthly_tokens_millions",
        "monthly_cost_inr",
        "annual_cost_inr",
        "monthly_savings_vs_v0_inr",
        "cost_reduction_pct",
        "cost_per_1k_correct_inr",
    ]
].copy()
tbl.columns = [
    "Variant",
    "Accuracy (%)",
    "Prompt Tokens",
    "Monthly Input (M Tokens)",
    "Monthly Input Cost (₹)",
    "Annual Input Cost (₹)",
    "Monthly Savings vs V0 (₹)",
    "Cost Reduction (%)",
    "Input Cost / 1k Correct Answers (₹)",
]
st.dataframe(
    tbl.style.format(
        {
            "Accuracy (%)": "{:.1f}%",
            "Prompt Tokens": "{:,.0f}",
            "Monthly Input (M Tokens)": "{:.2f}",
            "Monthly Input Cost (₹)": "₹{:,.2f}",
            "Annual Input Cost (₹)": "₹{:,.2f}",
            "Monthly Savings vs V0 (₹)": "₹{:,.2f}",
            "Cost Reduction (%)": "{:.1f}%",
            "Input Cost / 1k Correct Answers (₹)": "₹{:,.2f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.markdown(
    """
    <div class="research-card">
        <h4 style="margin-top:0;">Scope of Cost Model: Input Tokens vs. Total Production Expenses</h4>
        <p style="color:#334155;font-size:0.93rem;line-height:1.58;margin-bottom:0.4rem;">
            The calculator above models <strong>LLM prompt (input) token costs only</strong>, matching the CO5 cost benchmark:
            <code>Monthly Cost = (Monthly Questions × Avg Prompt Tokens / 1,000,000) × Price per 1M Input Tokens</code>.
        </p>
        <ul style="color:#334155;font-size:0.91rem;line-height:1.55;margin-bottom:0;">
            <li><strong>Output-Token Costs:</strong> Generated answer tokens are priced separately (typically 3×–4× higher per token than input tokens). Note that <strong>V3</strong> outputs slightly more tokens than V1 because it quotes a supporting sentence before answering.</li>
            <li><strong>Reranking & Embedding Compute:</strong> V1 and V3 require scoring top-10 candidate chunks with a cross-encoder or reranker API prior to pruning to top 4.</li>
            <li><strong>Infrastructure & Operations:</strong> Vector database hosting, document ingestion pipelines, caching, monitoring, and evaluation harness overhead are excluded from token-only figures.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)
