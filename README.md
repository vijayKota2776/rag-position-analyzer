# RAG Position Analyzer

- **GitHub Repository:** https://github.com/vijayKota2776/rag-position-analyzer
- **In-Depth Documentation:** [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md)
- **Live Deployed App:** *Not yet published — deploy via [Streamlit Community Cloud](https://share.streamlit.io/) (`vijayKota2776/rag-position-analyzer`, branch `main`, file `app.py`) or see [Deployment Guide](docs/PROJECT_DOCUMENTATION.md#9-cloud-deployment--live-links).*

An interactive research and analytical application investigating the **Lost-in-the-Middle Effect** in Retrieval-Augmented Generation (RAG) prompts, based on the case study:

> **Kutch Salt Workers Co-operative Federation — Does Position Matter? Testing the Lost-in-the-Middle Effect in a RAG Prompt (CO5)**

---

## 1. Project Introduction & Problem Statement

In Retrieval-Augmented Generation (RAG), placing many retrieved context chunks into a prompt exposes a critical failure mode: Large Language Models (LLMs) attend strongly to information at the **beginning** (primacy) and **end** (recency) of a prompt, while accuracy drops sharply when the supporting ("gold") chunk sits in the **middle**—a phenomenon known as the **Lost-in-the-Middle Effect**.

For the Kutch Salt Workers Co-operative Federation, burying key wage, welfare, or occupational safety facts in middle context slots (Positions 4–7) causes accuracy to drop by up to **24 percentage points** (from **88%** at Position 1 to **64%** at Position 6), while inflating prompt token expenditure across 10-chunk prompts.

**RAG Position Analyzer** quantifies this positional decay, evaluates four production mitigation strategies (**V0–V3**), computes statistical confidence intervals, models monthly token costs in INR (₹), simulates 10-chunk arrangements interactively, and provides an optional live LLM evaluation lab.

---

## 2. Technical Architecture

- **Frontend / Interactive Dashboard:** Streamlit (Light-mode analytical UI)
- **Data Processing & Numerical Modeling:** Pandas, NumPy
- **Interactive Visualizations:** Plotly (plus SciPy for statistical computations)
- **Offline Retrieval (Live Lab):** `scikit-learn` TF-IDF cosine retriever
- **Optional LLM Providers:** OpenAI, Anthropic, Google Gemini (BYO API key; never required for core analysis)
- **Automated Testing:** Pytest

```text
rag-position-analyzer/
├── app.py                              # Executive landing hub & navigation
├── pages/
│   ├── 1_Dashboard.py                  # Overview, KPIs, U-curve & monthly cost summary
│   ├── 2_Position_Analysis.py          # All 10 slots, quadratic U-curve fit & 95% CIs
│   ├── 3_Production_Analysis.py        # Weighted production accuracy vs V0 & uniform mean
│   ├── 4_Mitigation_Comparison.py      # V0–V3 accuracy gains, token savings & trade-offs
│   ├── 5_Token_Cost.py                 # Interactive INR input-token cost & savings model
│   ├── 6_Statistical_Analysis.py       # Wald/Wilson 95% CIs & McNemar paired sensitivity
│   ├── 7_Methodology.py                # Theory, mechanics, limitations & V3 recommendation
│   ├── 8_Experiment_Simulator.py       # Interactive 10-chunk gold/distractor simulator
│   └── 9_Live_RAG_Lab.py               # Optional live LLM evaluation on sample documents
├── src/
│   ├── data.py                         # Exact CO5 experimental datasets (A & B)
│   ├── analysis.py                     # Summary stats, U-curve fit, weighted production model
│   ├── statistics.py                   # 95% Wald/Wilson CIs & McNemar sensitivity tests
│   ├── cost_calculator.py              # Monthly/annual INR input-token cost modeling
│   ├── simulator.py                    # 10-slot chunk placement & historical estimates
│   ├── ui_theme.py                     # Shared light-mode analytical styling & KPI cards
│   └── rag/
│       ├── chunking.py                 # Sample document loader & sliding-window chunker
│       ├── retrieval.py                # Offline TF-IDF retriever & gold-slot arranger
│       ├── prompting.py                # Standard vs. V3 quote-evidence prompt builders
│       ├── llm_client.py               # Configurable OpenAI / Anthropic / Gemini client
│       └── evaluator.py                # Ground-truth keyword & token-F1 evaluator
├── data/sample_documents/              # Kutch salt-worker circulars & benchmark_qa.json
├── tests/
│   ├── test_core_calculations.py       # Unit tests for all CO5 calculations
│   └── test_rag_pipeline.py            # Unit tests for chunking, retrieval & evaluation
├── .streamlit/config.toml              # Light-theme configuration
├── requirements.txt
├── .env.example
└── README.md
```

---

## 3. Features

1. **Executive Dashboard:** Headline KPIs, U-shaped position accuracy curve, top mitigation summary, and monthly expenditure comparison.
2. **Position Analysis (1–10):** Interactive line chart with toggleable 95% Wald confidence bounds, degree-2 quadratic U-curve fit, and primacy/middle/recency breakdowns.
3. **Production Accuracy Calculator:** Weights Dataset A by production retriever probabilities (45% / 25% / 20% / 10%) and contrasts the expected accuracy against V0 measured (79%) and uniform mean (75.6%).
4. **Mitigation Comparison (V0–V3):** Side-by-side accuracy gains (percentage points & relative %), prompt token reductions, Pareto scatter chart, and strategy pros/cons.
5. **Token Cost Calculator:** Real-time monthly/annual INR cost & savings calculator (defaults: 30,000 queries/month at ₹30/M input tokens) with explicit separation of input tokens vs. output tokens and infrastructure expenses.
6. **Statistical Analysis:** 95% Wald & Wilson CIs, Position 5 vs. 7 and Position 1 vs. 6 comparisons, CI overlap caveats, and interactive paired-design McNemar sensitivity explorer.
7. **Methodology & Findings:** Clear conceptual guide and final recommendation for **V3** (85% accuracy, 57.5% token reduction, ₹2,295/mo).
8. **Interactive Experiment Simulator:** Rearrange 10 context chunks, place the gold chunk at any slot (1–10), and compare beginning/middle/end historical dataset estimates.
9. **Optional Live RAG Lab:** Run real queries on Kutch salt-worker wage, welfare, and safety circulars with OpenAI, Anthropic, or Gemini using your own API key.

---

## 4. Screenshots

> Run the application locally (`streamlit run app.py`) to explore interactive charts across all 9 pages. Screenshots of your local deployment can be placed under `docs/screenshots/` and linked here:
>
> - *Executive Dashboard (`1_Dashboard.py`)* — Key metrics, U-curve, and monthly cost bars
> - *Position Analysis (`2_Position_Analysis.py`)* — 10-slot accuracy profile with 95% CIs
> - *Experiment Simulator (`8_Experiment_Simulator.py`)* — 10-chunk slot visualizer

---

## 5. Datasets & Calculation Methodology

### Dataset A: Controlled Position Study (`n = 100` questions/position)
- Positions 1–10 accuracies: `88%, 84%, 77%, 70%, 66%, 64%, 68%, 73%, 80%, 86%`
- **All-position average:** `75.6%`
- **Best vs. worst gap:** `88% (Pos 1) − 64% (Pos 6) = 24.0 pp`
- **95% Wald Confidence Interval:** `CI = p ± 1.96 × √(p(1−p)/n)` (e.g., Pos 6: `54.6% – 73.4%`)

### Production Weighted Expected Accuracy
- Formula: `Expected Accuracy = Σ (Group Probability × Group Average Accuracy)`
- Group averages from Dataset A: Pos 1 (`88.0%`), Pos 2–3 (`80.5%`), Pos 4–7 (`67.0%`), Pos 8–10 (`79.67%`)
- Weights: `45%`, `25%`, `20%`, `10%` → Exact derived weighted expectation: **`81.09%`** (approx. `81.1%`; benchmark note `~81.8%`)

### Dataset B: Production Mitigations (`n = 1,000` queries)

| Variant | Strategy | Accuracy | Gain vs V0 | Prompt Tokens | Token Reduction | Monthly Cost (30k @ ₹30/M) |
|---|---|---:|---:|---:|---:|---:|
| **V0** | Baseline: 10 chunks in retriever order | 79% | 0 pp | 6,000 | 0.0% | ₹5,400 |
| **V1** | Rerank and keep top 4 | 83% | +4 pp (+5.06% rel.) | 2,400 | 60.0% | ₹2,160 |
| **V2** | Reorder 10 chunks (strongest at ends) | 81% | +2 pp (+2.53% rel.) | 6,000 | 0.0% | ₹5,400 |
| **V3** | **V1 + quote supporting sentence** | **85%** | **+6 pp (+7.59% rel.)** | **2,550** | **57.5%** | **₹2,295** |

**Recommendation:** **V3** delivers the highest accuracy (**85%**) and cuts input token cost by **57.5%** (**₹2,295/month** vs. **₹5,400/month**).

---

## 6. Installation & Running Locally

```bash
# 1. Clone the repository
git clone https://github.com/vijayKota2776/rag-position-analyzer.git
cd rag-position-analyzer

# 2. Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit application (no API key required)
streamlit run app.py
```

---

## 7. Optional Live LLM Integration

Pages 1–8 work **100% offline** without any API key. To run live experiments in **Page 9 (`9_Live_RAG_Lab.py`)**, provide an API key via any of these methods (never commit keys to Git):

1. **Session Sidebar Input:** Paste your key in the password-masked sidebar field during your session.
2. **Environment Variable:** Copy `.env.example` to `.env` and export `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`.
3. **Streamlit Secrets:** Add your key to `.streamlit/secrets.toml` (git-ignored).

---

## 8. Running Tests

```bash
pytest -v
```

---

## 9. Limitations & Future Improvements

- **Single-gold chunk assumption:** Multi-hop synthesis across multiple relevant chunks may alter middle-slot sensitivity.
- **Aggregate counts only:** Without item-level per-question pass/fail logs, exact McNemar statistics can only be bounded across feasible discordant pair scenarios.
- **Input-only cost scope:** Output tokens (slightly higher for V3 due to evidence quoting) and reranker compute should be included in full production TCO models.
- **Future work:** Add cross-encoder reranker latency benchmarking, multi-hop RAG evaluation sets, and automated batch sweeps across open-weight and frontier models.
