# RAG Position Analyzer — In-Depth Technical & Research Documentation

- **GitHub Repository:** https://github.com/vijayKota2776/rag-position-analyzer
- **Live Deployed Application:** *Pending cloud authentication — see [Section 9 (Cloud Deployment)](#9-cloud-deployment--live-links) to publish via Streamlit Community Cloud or Hugging Face Spaces.*
- **Case Study Reference:** *Kutch Salt Workers Co-operative Federation — Does Position Matter? Testing the Lost-in-the-Middle Effect in a RAG Prompt (CO5)*

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Theoretical Background: The Lost-in-the-Middle Effect](#2-theoretical-background-the-lost-in-the-middle-effect)
3. [System Architecture & Data Flow](#3-system-architecture--data-flow)
4. [Datasets & Experimental Design](#4-datasets--experimental-design)
5. [Mathematical & Statistical Methodology](#5-mathematical--statistical-methodology)
6. [Module & API Reference](#6-module--api-reference)
7. [Application Pages Walkthrough](#7-application-pages-walkthrough)
8. [Optional Live RAG Evaluation Pipeline](#8-optional-live-rag-evaluation-pipeline)
9. [Cloud Deployment & Live Links](#9-cloud-deployment--live-links)
10. [Testing & Verification](#10-testing--verification)
11. [Limitations & Future Roadmap](#11-limitations--future-roadmap)

---

## 1. Executive Summary

**RAG Position Analyzer** is a modular Python and Streamlit analytical platform built to measure, visualize, and mitigate context-position bias in Retrieval-Augmented Generation (RAG) systems.

Across the CO5 controlled position study (`n = 100` questions per position across 10 context slots), moving the single relevant ("gold") document chunk from **Position 1** to **Position 6** causes answer accuracy to fall by **24.0 percentage points**—from **88.0%** to **64.0%**, with an overall 10-slot arithmetic mean of **75.6%**.

Benchmarking four production pipeline configurations (`n = 1,000` queries) shows that **V3 (Rerank and keep top 4 + quote supporting sentence before answering)** achieves the optimal accuracy–cost trade-off:
- **85.0% accuracy** (**+6.0 percentage points** / **+7.59% relative improvement** over `V0` baseline `79.0%`).
- **2,550 prompt tokens/query** vs. **6,000** in `V0` (**57.5% input token reduction**).
- **₹2,295/month** estimated input-token cost vs. **₹5,400/month** in `V0` (at `30,000` monthly queries and `₹30` per million input tokens), saving **₹3,105/month** (**₹37,260/year**).

---

## 2. Theoretical Background: The Lost-in-the-Middle Effect

Decoder-only and encoder-decoder transformer models exhibit strong **serial-position effects** when reading long prompts:

1. **Primacy Bias (Positions 1–3, mean `83.0%`):** Early context chunks appear immediately after system instructions and accumulate disproportionate attention ("attention sinks"), making facts in Position 1 (`88.0%`) and Position 2 (`84.0%`) highly retrievable during generation.
2. **Middle Trough (Positions 4–7, mean `67.0%`):** Passages flanked by distractors on both sides suffer from positional distance decay (e.g., Rotary Position Embedding attenuation) and attention dilution, dropping to `66.0%` (Pos 5), `64.0%` (Pos 6), and `68.0%` (Pos 7).
3. **Recency Recovery (Positions 8–10, mean `79.7%`):** Chunks near the end of the context window lie directly adjacent to the user question and autoregressive decoding step, recovering to `80.0%` (Pos 9) and `86.0%` (Pos 10).

---

## 3. System Architecture & Data Flow

The application separates **deterministic case-study data & math** (`src/`), **presentation & Plotly visuals** (`app.py`, `pages/`), and the **optional live LLM experiment engine** (`src/rag/`).

```text
+-----------------------------------------------------------------------+
|                       Streamlit Multi-Page UI                         |
|  app.py + pages/1_Dashboard .. 8_Experiment_Simulator + 9_Live_RAG    |
+-----------------------------------+-----------------------------------+
                                    |
         +--------------------------+--------------------------+
         v                                                     v
+-----------------------------------+     +-----------------------------+
|   Core Analytical Engine (src/)   |     | Optional Live RAG (src/rag/)|
|  - data.py (Datasets A & B)       |     |  - chunking.py              |
|  - analysis.py (U-curve, weights) |     |  - retrieval.py (TF-IDF)    |
|  - statistics.py (Wald, Wilson,   |     |  - prompting.py (Std / V3)  |
|    McNemar sensitivity)           |     |  - llm_client.py (OAI/Ant/  |
|  - cost_calculator.py (INR TCO)   |     |    Gemini via .env/secrets) |
|  - simulator.py (10-slot visual)  |     |  - evaluator.py (KW + F1)   |
+-----------------------------------+     +-----------------------------+
```

### Design Principles
- **Zero hardcoded derived results:** Every KPI, chart series, confidence interval, and cost metric in the UI is computed dynamically from raw inputs in `src/data.py`.
- **Offline-first reliability:** Pages 1–8 and all TF-IDF/prompt-preview features on Page 9 execute with **zero API keys** and zero external network calls.
- **Strict separation of benchmarks vs. live trials:** Case-study CO5 datasets are explicitly isolated from live experimental runs on Page 9.

---

## 4. Datasets & Experimental Design

### 4.1 Dataset A: Controlled Position Accuracy (`n = 100` per position)

| Position | Zone | Correct / 100 | Accuracy | Wald 95% CI | Wilson 95% CI |
|---:|---|---:|---:|---:|---:|
| 1 | Beginning (Primacy) | 88 | 88.0% | 81.6% – 94.4% | 80.2% – 93.0% |
| 2 | Beginning (Primacy) | 84 | 84.0% | 76.8% – 91.2% | 75.6% – 89.9% |
| 3 | Beginning (Primacy) | 77 | 77.0% | 68.8% – 85.2% | 67.8% – 84.2% |
| 4 | Middle (Lost-in-the-Middle) | 70 | 70.0% | 61.0% – 79.0% | 60.4% – 78.1% |
| 5 | Middle (Lost-in-the-Middle) | 66 | 66.0% | 56.7% – 75.3% | 56.3% – 74.5% |
| 6 | Middle (Lost-in-the-Middle) | 64 | 64.0% | 54.6% – 73.4% | 54.2% – 72.7% |
| 7 | Middle (Lost-in-the-Middle) | 68 | 68.0% | 58.9% – 77.1% | 58.3% – 76.3% |
| 8 | End (Recency) | 73 | 73.0% | 64.3% – 81.7% | 63.6% – 80.7% |
| 9 | End (Recency) | 80 | 80.0% | 72.2% – 87.8% | 71.1% – 86.7% |
| 10 | End (Recency) | 86 | 86.0% | 79.2% – 92.8% | 77.9% – 91.5% |

### 4.2 Dataset B: Production Mitigation Benchmarks (`n = 1,000` queries)

| Variant | Description | Chunks Kept | Accuracy | Gain vs V0 (pp) | Relative Gain | Prompt Tokens | Token Reduction |
|---|---|---:|---:|---:|---:|---:|---:|
| **V0** | Baseline: 10 chunks in retriever order | 10 | 79.0% | 0.0 pp | 0.00% | 6,000 | 0.0% |
| **V1** | Rerank and keep top 4 | 4 | 83.0% | +4.0 pp | +5.06% | 2,400 | 60.0% |
| **V2** | Reorder 10 chunks, strongest at beginning and end | 10 | 81.0% | +2.0 pp | +2.53% | 6,000 | 0.0% |
| **V3** | **V1 + quote supporting sentence before answering** | **4** | **85.0%** | **+6.0 pp** | **+7.59%** | **2,550** | **57.5%** |

---

## 5. Mathematical & Statistical Methodology

### 5.1 U-Shaped Quadratic Fit (`src/analysis.py`)
A degree-2 polynomial is fitted over positions $x \in \{1, \dots, 10\}$ and percentage accuracies $y$:
$$\hat{y}(x) = a x^2 + b x + c$$
Positive leading coefficient ($a > 0$) quantifies upward U-curvature, evaluated via coefficient of determination $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ ($R^2 > 0.90$ on Dataset A).

### 5.2 Weighted Production Expected Accuracy (`src/analysis.py`)
Given production retriever position probabilities (`Pos 1: 45%`, `Pos 2–3: 25%`, `Pos 4–7: 20%`, `Pos 8–10: 10%`):
$$\text{Expected Accuracy} = \sum_{g} P(\text{Group}_g) \times \overline{\text{Accuracy}}_g$$
Substituting Dataset A group means (`88.0%`, `80.5%`, `67.0%`, `79.67%`):
$$0.45(88.0) + 0.25(80.5) + 0.20(67.0) + 0.10(79.6667) = 81.0917\%$$
- Exceeds the uniform 10-slot mean (`75.6%`) by `+5.49 pp` because retrievers front-load gold chunks into Positions 1–3 (`70%` combined weight).
- Exceeds measured `V0` (`79.0%`) by `+2.09 pp` because controlled Dataset A guarantees 1 gold chunk in the top 10, whereas live queries encounter multi-hop synthesis, ambiguous wording, and top-10 retrieval misses.

### 5.3 Confidence Intervals & Paired Design Guardrails (`src/statistics.py`)
- **Approximate 95% Wald CI:** $\text{CI}_{95\%} = p \pm 1.96 \sqrt{\frac{p(1-p)}{n}}$ (clipped to $[0, 1]$). At Position 6 ($p = 0.64, n = 100$): $0.64 \pm 0.09408 \rightarrow [54.6\%, 73.4\%]$.
- **Wilson Score 95% CI:** Provided alongside Wald intervals for better boundary coverage at extreme proportions.
- **No significance claims from CI overlap alone:** Overlapping intervals (e.g., Pos 5 `66%` vs. Pos 7 `68%`) or non-overlapping intervals (Pos 1 `88%` vs. Pos 6 `64%`) are never used alone to assert formal p-value thresholds.
- **Paired McNemar Sensitivity:** Because the same `n = 100` questions are tested across positions, observations are paired. Without raw item-level binary logs, `mcnemar_paired_sensitivity()` enumerates all feasible discordant pair combinations $(b, c)$ satisfying $b - c = \text{correct}_A - \text{correct}_B$ and evaluates exact two-sided binomial tests via `scipy.stats.binomtest`.

### 5.4 Input Token Cost Modeling (`src/cost_calculator.py`)
$$\text{Monthly Cost (₹)} = \frac{\text{Monthly Questions} \times \text{Avg Prompt Tokens}}{1{,}000{,}000} \times \text{Price per 1M Input Tokens}$$
Default benchmark (`30,000` queries/month, `₹30` per 1M tokens):
- `V0`: `₹5,400/mo` (`₹64,800/yr`)
- `V1`: `₹2,160/mo` (`₹25,920/yr`, saves `₹3,240/mo`)
- `V2`: `₹5,400/mo` (`₹64,800/yr`, saves `₹0/mo`)
- `V3`: `₹2,295/mo` (`₹27,540/yr`, saves `₹3,105/mo`)

Input-token accounting explicitly excludes output-token charges (slightly higher in `V3` due to quoted evidence), cross-encoder reranker latency/compute, and vector store hosting.

---

## 6. Module & API Reference

| Module | Key Symbols | Responsibility |
|---|---|---|
| `src/data.py` | `CASE_STUDY_TITLE`, `PositionGroupWeight`, `get_position_accuracy_df`, `get_mitigations_df` | Authoritative CO5 datasets A & B and domain constants |
| `src/analysis.py` | `PositionSummary`, `compute_position_summary`, `compute_quadratic_trend_series`, `compute_production_expected_accuracy`, `compute_mitigation_comparison` | Summary metrics, U-curve fit, weighted production calculation, mitigation deltas |
| `src/statistics.py` | `ConfidenceInterval`, `compute_wald_ci`, `compute_wilson_ci`, `compute_position_confidence_intervals`, `compare_two_positions_independent`, `mcnemar_paired_sensitivity` | Wald/Wilson CIs, two-proportion z-test baseline, exact McNemar paired sweep |
| `src/cost_calculator.py` | `calculate_monthly_input_cost`, `compute_variant_costs` | Monthly/annual INR costs, V0 savings, cost per 1k correct answers |
| `src/simulator.py` | `SimulatedChunk`, `SAMPLE_GOLD_CHUNK`, `build_prompt_arrangement`, `get_simulated_position_estimate`, `compare_zone_placements` | 10-slot visual context rearrangement & historical estimate lookup |
| `src/ui_theme.py` | `PALETTE`, `apply_research_theme`, `render_kpi_card`, `style_plotly_figure` | Shared light-mode CSS, KPI cards, Plotly layout defaults |
| `src/rag/chunking.py` | `DocumentChunk`, `split_text_into_chunks`, `load_sample_corpus_chunks`, `load_benchmark_qa` | Loads Kutch circulars & splits into overlapping word windows |
| `src/rag/retrieval.py` | `RetrievedChunk`, `LocalTfidfRetriever`, `place_gold_chunk_at_position`, `reorder_u_shaped` | Offline TF-IDF cosine ranking, gold-slot placement, V2 U-shape reordering |
| `src/rag/prompting.py` | `estimate_tokens`, `build_rag_prompt` | Standard (`V0–V2`) and quote-first (`V3`) prompt builders |
| `src/rag/llm_client.py` | `LLMResponse`, `resolve_api_key`, `call_llm` | Key resolution (`.env` / `st.secrets` / session) & OpenAI/Anthropic/Gemini calls |
| `src/rag/evaluator.py` | `EvaluationResult`, `evaluate_answer` | Normalized keyword fact check and token-F1 scoring |

---

## 7. Application Pages Walkthrough

1. **`app.py` (Home Hub):** Headline KPIs and direct navigation links to all 9 modules.
2. **`1_Dashboard.py`:** Executive overview combining the U-shaped position curve, monthly expenditure bars, Lost-in-the-Middle summary, and V3 highlight.
3. **`2_Position_Analysis.py`:** All 10 positions with interactive 95% CI toggle, quadratic regression overlay, best/worst callouts, and zone breakdown.
4. **`3_Production_Analysis.py`:** Weighted expected accuracy calculator with adjustable group weights and reconciliation against `V0` (`79.0%`) and uniform mean (`75.6%`).
5. **`4_Mitigation_Comparison.py`:** `V0`–`V3` comparison table, Accuracy vs. Prompt Tokens Pareto plot, relative gain vs. token savings grouped bar chart, and strategy pros/cons.
6. **`5_Token_Cost.py`:** Interactive volume, INR rate, and per-variant token length simulator with annual savings and TCO scope boundary.
7. **`6_Statistical_Analysis.py`:** Wald vs. Wilson 95% CI comparisons, Position 5 vs. 7 and Position 1 vs. 6 contrasts, overlap guardrails, and interactive McNemar sensitivity table.
8. **`7_Methodology.py`:** Conceptual explanation of RAG, gold/distractor chunks, attention sinks, reranking, evidence quoting, limitations, and V3 recommendation.
9. **`8_Experiment_Simulator.py`:** Interactive 10-chunk slot visualizer with Beginning/Middle/End presets and distractor ordering controls (explicitly labeled as historical Dataset A estimates).
10. **`9_Live_RAG_Lab.py`:** Optional live LLM experiment runner over the 4 Kutch circulars and 5 ground-truth Q&As with CSV export.

---

## 8. Optional Live RAG Evaluation Pipeline

The sample knowledge base in `data/sample_documents/` covers:
- `01_wages_and_piece_rates.txt` (agariya piece rates, advances, loan deduction cap)
- `02_worker_welfare_and_housing.txt` (potable water, creches, education stipend, monsoon insurance)
- `03_occupational_safety_and_ppe.txt` (gumboots, UV sunglasses, heat-stress rest hours)
- `04_cooperative_operations_and_distractors.txt` (Baumé logs, weighbridges, audit stats)
- `benchmark_qa.json` (5 predefined ground-truth questions with required keywords and gold hints)

API keys are resolved in strict precedence without ever writing secrets to source control:
1. Explicit session password input in `9_Live_RAG_Lab.py`
2. Environment variables / `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`)
3. `.streamlit/secrets.toml` (git-ignored)

---

## 9. Cloud Deployment & Live Links

- **GitHub Repository:** https://github.com/vijayKota2776/rag-position-analyzer

### Option A: Deploy to Streamlit Community Cloud (Recommended, Free)
1. Sign in at https://share.streamlit.io/ with your GitHub account (`vijayKota2776`).
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Set:
   - **Repository:** `vijayKota2776/rag-position-analyzer`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**. Once live, record the resulting `https://<app-name>.streamlit.app` URL at the top of `README.md` and this document.

### Option B: Deploy to Hugging Face Spaces (CLI)
1. Authenticate locally via `hf auth login`.
2. Create a Streamlit Space pointing to this repository (`sdk: streamlit`, `app_file: app.py`).

---

## 10. Testing & Verification

Run the full automated test suite:
```bash
python3 -m pytest -v
```

Test coverage (`15` tests across 2 files):
- `tests/test_core_calculations.py` (`8` tests): Dataset integrity, mean/best/worst/gap metrics, weighted expected production accuracy, Position 6 Wald CI (`54.6%–73.4%`), statistical comparisons, mitigation pp/relative gains and token reductions, default INR costs, and simulator slot placement.
- `tests/test_rag_pipeline.py` (`7` tests): Sample corpus chunking, TF-IDF retrieval and gold-slot placement (slots 1, 6, 10), V2 U-shaped reordering, quote-mode prompting, ground-truth evaluation, API key precedence, and mocked OpenAI/Anthropic/Gemini client calls.

---

## 11. Limitations & Future Roadmap

- **Single-gold chunk setup:** Multi-hop questions needing synthesis across multiple gold chunks can exhibit different positional decay curves.
- **Aggregate percentages only:** Item-level binary logs are unavailable in CO5 summary tables, requiring sensitivity ranges for McNemar tests.
- **Output & reranker TCO:** Input-only token costs omit reranker inference compute and V3's extra output tokens from quoted sentences.
- **Next enhancements:** Cross-encoder reranker latency benchmarks, multi-hop evaluation sets, and automated live sweeps across open-weight and frontier LLMs.
