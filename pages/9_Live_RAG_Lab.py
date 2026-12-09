"""Page 9: Optional Live RAG Integration Lab."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.rag.chunking import load_benchmark_qa, load_sample_corpus_chunks
from src.rag.evaluator import evaluate_answer
from src.rag.llm_client import PROVIDER_DEFAULT_MODELS, PROVIDER_ENV_VARS, call_llm, resolve_api_key
from src.rag.prompting import build_rag_prompt
from src.rag.retrieval import LocalTfidfRetriever, place_gold_chunk_at_position
from src.ui_theme import PALETTE, apply_research_theme, render_kpi_card, style_plotly_figure

st.set_page_config(page_title="Live RAG Lab | RAG Position Analyzer", page_icon="🔌", layout="wide")

apply_research_theme(
    page_title="Optional Live RAG Experiment Lab",
    page_subtitle="Test real LLM behavior across gold-chunk positions using sample Kutch Salt Workers documents.",
)

st.warning(
    "**Case-Study vs. Live Results:** Any trials executed on this page reflect **live experimental runs** "
    "on the 4 sample documents below and your chosen LLM—completely separate from the CO5 case-study datasets (Pages 1–8). "
    "No API key is required to explore the rest of the application."
)

chunks = load_sample_corpus_chunks()
qa_items = load_benchmark_qa()
retriever = LocalTfidfRetriever(chunks)

with st.sidebar:
    st.subheader("Live LLM Configuration (Optional)")
    provider = st.selectbox("LLM Provider", options=["openai", "anthropic", "gemini"], index=0)
    model_name = st.text_input("Model Name", value=PROVIDER_DEFAULT_MODELS[provider])
    session_api_key = st.text_input(
        f"API Key (Optional — or set {PROVIDER_ENV_VARS[provider]})",
        type="password",
        help="Held in browser session memory only; never saved to source code or disk.",
    )
    resolved = resolve_api_key(provider, session_api_key)
    if resolved:
        st.success(f"API key detected for `{provider}`.")
    else:
        st.info(
            f"No key active for `{provider}`. Retrieval & prompt preview still work offline; "
            "enter a key or set it in `.env` / `.streamlit/secrets.toml` to run live LLM calls."
        )

if "live_rag_logs" not in st.session_state:
    st.session_state["live_rag_logs"] = []

col_q, col_cfg = st.columns((1.2, 1.0))
with col_q:
    qa_labels = [f"{item['id']}: {item['question']}" for item in qa_items]
    selected_idx = st.selectbox("Select Ground-Truth Benchmark Question", options=range(len(qa_items)), format_func=lambda i: qa_labels[i])
    qa = qa_items[selected_idx]

with col_cfg:
    positions_to_test = st.multiselect(
        "Gold Chunk Positions to Test",
        options=list(range(1, 11)),
        default=[1, 6, 10],
        help="Slide the gold chunk into multiple prompt slots to test live position sensitivity.",
    )
    quote_mode = st.checkbox("Enable V3 Evidence-Quoting Prompt", value=False)
    total_slots = st.slider("Total Context Chunks in Prompt", min_value=4, max_value=10, value=10)

retrieved = retriever.retrieve(
    query=str(qa["question"]),
    top_k=min(10, len(chunks)),
    gold_hint=str(qa["gold_snippet_hint"]),
)

st.subheader("Offline Corpus Retrieval & Prompt Preview")
preview_pos = positions_to_test[0] if positions_to_test else 1
preview_pos = min(preview_pos, total_slots)
arranged_preview = place_gold_chunk_at_position(
    retrieved=retrieved,
    target_position=preview_pos,
    total_slots=total_slots,
    gold_hint=str(qa["gold_snippet_hint"]),
    fallback_corpus=chunks,
)
preview_prompt = build_rag_prompt(
    question=str(qa["question"]),
    chunks=arranged_preview,
    quote_evidence=quote_mode,
)

with st.expander(f"Preview Retrieved Chunks & Prompt (Gold placed at Slot {preview_pos})", expanded=False):
    st.markdown(
        f"**Expected Ground-Truth Answer:** `{qa['expected_answer']}` | "
        f"**Estimated Prompt Tokens:** ~{preview_prompt['estimated_prompt_tokens']}"
    )
    preview_rows = [
        {
            "Slot": i + 1,
            "Gold?": "GOLD" if item.is_gold else "Distractor",
            "Source": item.chunk.source,
            "TF-IDF Score": round(item.score, 4),
            "Snippet": item.chunk.text[:140] + ("..." if len(item.chunk.text) > 140 else ""),
        }
        for i, item in enumerate(arranged_preview)
    ]
    st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

run_col1, run_col2 = st.columns((1.0, 2.0))
with run_col1:
    run_btn = st.button(
        "Run Live LLM Evaluation",
        type="primary",
        disabled=(not resolved or not positions_to_test),
        use_container_width=True,
    )
with run_col2:
    if not resolved:
        st.caption("Provide an API key in the sidebar (or via environment / Streamlit secrets) to enable live LLM execution.")

if run_btn and resolved and positions_to_test:
    progress = st.progress(0)
    for step_idx, pos in enumerate(positions_to_test, start=1):
        clamped_pos = min(pos, total_slots)
        arranged = place_gold_chunk_at_position(
            retrieved=retrieved,
            target_position=clamped_pos,
            total_slots=total_slots,
            gold_hint=str(qa["gold_snippet_hint"]),
            fallback_corpus=chunks,
        )
        prompt_payload = build_rag_prompt(
            question=str(qa["question"]),
            chunks=arranged,
            quote_evidence=quote_mode,
        )
        try:
            resp = call_llm(
                provider=provider,
                system_prompt=prompt_payload["system"],
                user_prompt=prompt_payload["user"],
                model=model_name,
                api_key=resolved,
            )
            eval_res = evaluate_answer(
                prediction=resp.text,
                expected_answer=str(qa["expected_answer"]),
                required_keywords=list(qa["required_keywords"]),
            )
            st.session_state["live_rag_logs"].append(
                {
                    "question_id": qa["id"],
                    "provider": resp.provider,
                    "model": resp.model,
                    "position": clamped_pos,
                    "total_chunks": total_slots,
                    "quote_mode": quote_mode,
                    "is_correct": eval_res.is_correct,
                    "token_f1": round(eval_res.token_f1, 3),
                    "input_tokens": resp.input_tokens or int(prompt_payload["estimated_prompt_tokens"]),
                    "output_tokens": resp.output_tokens or 0,
                    "latency_ms": round(resp.latency_ms, 1),
                    "model_answer": resp.text,
                    "expected_answer": qa["expected_answer"],
                }
            )
        except Exception as exc:
            st.error(f"LLM call failed at position {clamped_pos}: {exc}")
        progress.progress(step_idx / len(positions_to_test))

if st.session_state["live_rag_logs"]:
    st.subheader("Live Experimental Run Results (Session Log)")
    logs_df = pd.DataFrame(st.session_state["live_rag_logs"])

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Live Trials Run", str(len(logs_df)))
    with m2:
        live_acc = float(logs_df["is_correct"].mean()) * 100.0
        render_kpi_card("Live Pass Rate", f"{live_acc:.1f}%", delta_color=PALETTE["primary"])
    with m3:
        avg_in_tok = float(logs_df["input_tokens"].mean())
        render_kpi_card("Avg Input Tokens", f"{avg_in_tok:,.0f}")
    with m4:
        avg_lat = float(logs_df["latency_ms"].mean())
        render_kpi_card("Avg Latency", f"{avg_lat:,.0f} ms")

    pos_perf = logs_df.groupby("position", as_index=False)["is_correct"].mean()
    pos_perf["accuracy_pct"] = pos_perf["is_correct"] * 100.0
    fig_live = go.Figure(
        data=[
            go.Bar(
                x=pos_perf["position"],
                y=pos_perf["accuracy_pct"],
                marker_color=PALETTE["primary"],
                text=[f"{v:.0f}%" for v in pos_perf["accuracy_pct"]],
                textposition="outside",
            )
        ]
    )
    fig_live.update_xaxes(title_text="Gold Chunk Position (Live Trials)", dtick=1)
    fig_live.update_yaxes(title_text="Pass Rate (%)", range=[0, 115])
    style_plotly_figure(fig_live, height=320)
    st.plotly_chart(fig_live, use_container_width=True)

    st.dataframe(logs_df, use_container_width=True, hide_index=True)

    dl_col, clr_col = st.columns((1.0, 1.0))
    with dl_col:
        st.download_button(
            "Download Live Results (CSV)",
            data=logs_df.to_csv(index=False).encode("utf-8"),
            file_name="live_rag_results.csv",
            mime="text/csv",
        )
    with clr_col:
        if st.button("Clear Session Run Log"):
            st.session_state["live_rag_logs"] = []
            st.rerun()
