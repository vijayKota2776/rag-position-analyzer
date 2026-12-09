"""Page 7: Methodology and Findings."""

import streamlit as st

from src.analysis import compute_mitigation_comparison, compute_position_summary
from src.cost_calculator import compute_variant_costs
from src.ui_theme import apply_research_theme

st.set_page_config(page_title="Methodology & Findings | RAG Position Analyzer", page_icon="📚", layout="wide")

apply_research_theme(
    page_title="Methodology, Mechanisms & Final Findings",
    page_subtitle="Conceptual grounding, experimental design, cognitive/architectural causes, limitations, and production recommendation.",
)

summary = compute_position_summary()
mit_df = compute_mitigation_comparison().set_index("variant")
cost_df = compute_variant_costs().set_index("variant")
v3 = mit_df.loc["V3"]
v0 = mit_df.loc["V0"]
v3_cost = cost_df.loc["V3"]
v0_cost = cost_df.loc["V0"]

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        <div class="research-card">
            <h4 style="margin-top:0;">1. Core Concepts: RAG, Gold Chunks & Distractors</h4>
            <p style="color:#334155;font-size:0.92rem;line-height:1.58;">
                <strong>Retrieval-Augmented Generation (RAG)</strong> grounds an LLM by fetching relevant document
                snippets from a knowledge base (such as co-operative wage schedules and safety manuals) and pasting
                them into the prompt before generating an answer.
            </p>
            <ul style="color:#334155;font-size:0.92rem;line-height:1.58;margin-bottom:0;">
                <li><strong>Gold Chunk:</strong> The single passage containing the authoritative fact required to answer the question correctly.</li>
                <li><strong>Distractor Chunks:</strong> Topically adjacent but non-answering passages (e.g., brine logs, rainfall records, or audit notes) returned by a dense/BM25 retriever.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        f"""
        <div class="research-card">
            <h4 style="margin-top:0;">2. How the Position Experiment Works</h4>
            <p style="color:#334155;font-size:0.92rem;line-height:1.58;margin-bottom:0;">
                To isolate position sensitivity from retrieval quality, each of the <strong>100 benchmark questions</strong>
                is paired with 1 gold chunk and 9 distractor chunks (10 chunks total, ~6,000 prompt tokens).
                The exact same question and chunk set are evaluated 10 times, systematically sliding the gold chunk from
                <strong>Position 1</strong> (prompt start) through <strong>Position 10</strong> (prompt end).
                Separately, four production pipelines (<strong>V0–V3</strong>) are evaluated on <strong>1,000 production queries</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

c3, c4 = st.columns(2)
with c3:
    st.markdown(
        f"""
        <div class="research-card">
            <h4 style="margin-top:0;">3. Why the Lost-in-the-Middle Effect Occurs</h4>
            <p style="color:#334155;font-size:0.92rem;line-height:1.58;margin-bottom:0;">
                Transformer self-attention and causal positional encodings (e.g., RoPE decay and attention sinks)
                create asymmetric recall across long contexts. Initial tokens anchor global attention states
                (<strong>primacy: {summary.primacy_avg_pct:.1f}%</strong>), while tokens right before the user query
                benefit from short-range recency attention (<strong>recency: {summary.recency_avg_pct:.1f}%</strong>).
                Chunks stranded in the middle (Positions 4–7) compete with surrounding distractors and receive
                attenuated attention weights, driving accuracy down to <strong>{summary.worst_accuracy_pct:.0f}%</strong> at Position {summary.worst_position}.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c4:
    st.markdown(
        """
        <div class="research-card">
            <h4 style="margin-top:0;">4. Why Reranking & Evidence Quoting Help</h4>
            <ul style="color:#334155;font-size:0.92rem;line-height:1.58;margin-bottom:0;">
                <li><strong>Why Reranking + Pruning Helps (V1 & V3):</strong> A cross-encoder reranker jointly scores
                query–chunk pairs, pushing the gold chunk into the top 4 and discarding 6 irrelevant distractors.
                With only 4 chunks (~2,400 tokens), there is no deep middle zone—removing both positional decay and distractor noise.</li>
                <li><strong>Why Evidence Quoting Helps (V3):</strong> Requiring the model to quote the exact supporting
                sentence before answering acts as explicit extractive Chain-of-Thought: it forces attention to lock onto
                verified text prior to synthesis, adding another +2 pp over V1 for only +150 prompt tokens.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="research-card">
        <h4 style="margin-top:0;">5. Experimental Limitations</h4>
        <ul style="color:#334155;font-size:0.92rem;line-height:1.58;margin-bottom:0;">
            <li><strong>Single-Gold Assumption:</strong> Dataset A tests single-fact lookup with 1 gold chunk; multi-hop queries requiring synthesis across multiple chunks may show different degradation profiles.</li>
            <li><strong>Fixed Context Length (10 Chunks / 6,000 Tokens):</strong> Larger contexts (32k–128k tokens) or different model families can shift the severity and depth of the U-curve.</li>
            <li><strong>Aggregate Percentages Without Item-Level Logs:</strong> Summary accuracy rates per position prevent direct calculation of paired McNemar discordant counts without raw per-question logs.</li>
            <li><strong>Input-Only Cost Accounting:</strong> Reported INR savings measure input prompt tokens only; reranker compute and V3's slightly longer quoted outputs must be tracked in full TCO budgets.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="research-card" style="border-left: 5px solid #059669; background: #F0FDF4;">
        <span class="badge badge-green">Final Production Recommendation: V3</span>
        <h3 style="margin:0.5rem 0 0.35rem 0; color:#065F46;">
            Adopt V3: Rerank & Retain Top 4 Chunks + Quote Supporting Sentence Before Answering
        </h3>
        <p style="color:#1E293B;font-size:0.95rem;line-height:1.6;">
            Across all evaluated strategies, <strong>V3</strong> delivers the optimal Pareto balance of answer reliability and input token efficiency:
        </p>
        <ul style="color:#1E293B;font-size:0.94rem;line-height:1.6;margin-bottom:0;">
            <li><strong>{v3['accuracy_pct']:.0f}% production accuracy</strong> — a <strong>+{v3['pp_improvement']:.0f} percentage-point</strong> gain over V0 ({v0['accuracy_pct']:.0f}%) and +2 pp over V1 ({mit_df.loc['V1', 'accuracy_pct']:.0f}%).</li>
            <li><strong>{int(v3['prompt_tokens']):,} prompt tokens</strong> vs. {int(v0['prompt_tokens']):,} in V0 — a <strong>{v3['token_reduction_pct']:.1f}% reduction in input tokens</strong>.</li>
            <li><strong>₹{v3_cost['monthly_cost_inr']:,.0f} estimated monthly input cost</strong> vs. ₹{v0_cost['monthly_cost_inr']:,.0f} for V0 (at 30,000 queries/month, ₹30/M tokens), saving <strong>₹{v3_cost['monthly_savings_vs_v0_inr']:,.0f}/month</strong> (₹{v3_cost['annual_savings_vs_v0_inr']:,.0f}/year).</li>
            <li><strong>Auditability:</strong> Quoting the supporting sentence gives Salt Workers Co-operative staff verifiable source traceability alongside higher accuracy.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)
