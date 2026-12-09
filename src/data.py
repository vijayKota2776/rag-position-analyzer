"""Exact experimental datasets and domain constants for the Kutch Salt Workers Co-operative Federation (CO5) study."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import pandas as pd


CASE_STUDY_TITLE = (
    "Kutch Salt Workers Co-operative Federation — "
    "Does Position Matter? Testing the Lost-in-the-Middle Effect in a RAG Prompt (CO5)"
)

QUESTIONS_PER_POSITION: int = 100
PRODUCTION_QUESTION_COUNT: int = 1000
DEFAULT_MONTHLY_QUESTIONS: int = 30_000
DEFAULT_INPUT_TOKEN_PRICE_INR_PER_M: float = 30.0
DEFAULT_CHUNKS_IN_PROMPT: int = 10

# Dataset A: Position Accuracy (100 questions per position)
POSITION_ACCURACY_RAW: List[Tuple[int, float]] = [
    (1, 0.88),
    (2, 0.84),
    (3, 0.77),
    (4, 0.70),
    (5, 0.66),
    (6, 0.64),
    (7, 0.68),
    (8, 0.73),
    (9, 0.80),
    (10, 0.86),
]

# Dataset B: Production Mitigations (1,000 production questions)
MITIGATION_VARIANTS_RAW: List[Dict[str, object]] = [
    {
        "variant": "V0",
        "name": "Baseline (Retriever Order)",
        "description": "Baseline: 10 chunks in retriever order",
        "accuracy": 0.79,
        "prompt_tokens": 6000,
        "chunks_kept": 10,
        "strategy_type": "Baseline",
        "pros": [
            "No reranking or prompt-engineering overhead.",
            "Preserves full top-10 retrieved context.",
        ],
        "cons": [
            "High input token consumption (6,000 tokens/query).",
            "Suffers from Lost-in-the-Middle degradation when gold chunk ranks 4–7.",
            "Distractor chunks dilute LLM attention.",
        ],
    },
    {
        "variant": "V1",
        "name": "Rerank Top 4",
        "description": "Rerank and keep top 4",
        "accuracy": 0.83,
        "prompt_tokens": 2400,
        "chunks_kept": 4,
        "strategy_type": "Reranking + Pruning",
        "pros": [
            "Cuts prompt tokens by 60.0% (6,000 → 2,400).",
            "Eliminates most low-relevance distractor chunks.",
            "Eliminates the deep middle zone (positions 5–7).",
        ],
        "cons": [
            "Adds small cross-encoder/reranker latency.",
            "Risk of dropping a relevant chunk if top-4 recall fails.",
        ],
    },
    {
        "variant": "V2",
        "name": "U-Shape Reorder (10 Chunks)",
        "description": "Reorder 10 chunks, strongest at beginning and end",
        "accuracy": 0.81,
        "prompt_tokens": 6000,
        "chunks_kept": 10,
        "strategy_type": "Context Reordering",
        "pros": [
            "Zero token loss if all 10 chunks must remain in prompt.",
            "Exploits primacy and recency attention bias (+2 pp over V0).",
        ],
        "cons": [
            "Does not reduce prompt tokens (still 6,000 tokens).",
            "Distractor noise still hurts accuracy relative to V1/V3.",
        ],
    },
    {
        "variant": "V3",
        "name": "Rerank Top 4 + Quote Evidence",
        "description": "V1 + quote supporting sentence before answering",
        "accuracy": 0.85,
        "prompt_tokens": 2550,
        "chunks_kept": 4,
        "strategy_type": "Rerank + Grounded Extraction",
        "pros": [
            "Highest accuracy (85%, +6 pp over V0).",
            "57.5% input token reduction vs V0 (only +150 prompt tokens over V1).",
            "Forces explicit grounding before answer synthesis, reducing hallucinations.",
        ],
        "cons": [
            "Slightly longer output tokens due to quoted evidence sentence.",
            "Requires reranker step + prompt instruction adherence.",
        ],
    },
]


@dataclass(frozen=True)
class PositionGroupWeight:
    """Probability weight for a contiguous group of gold-chunk positions in production."""

    label: str
    positions: Tuple[int, ...]
    probability: float


DEFAULT_PRODUCTION_POSITION_GROUPS: List[PositionGroupWeight] = [
    PositionGroupWeight(label="Position 1", positions=(1,), probability=0.45),
    PositionGroupWeight(label="Positions 2–3", positions=(2, 3), probability=0.25),
    PositionGroupWeight(label="Positions 4–7", positions=(4, 5, 6, 7), probability=0.20),
    PositionGroupWeight(label="Positions 8–10", positions=(8, 9, 10), probability=0.10),
]


def get_position_accuracy_df() -> pd.DataFrame:
    """Return Dataset A as a structured DataFrame with derived counts."""
    rows = []
    for pos, acc in POSITION_ACCURACY_RAW:
        if pos <= 3:
            zone = "Beginning (Primacy)"
        elif pos <= 7:
            zone = "Middle (Lost-in-the-Middle)"
        else:
            zone = "End (Recency)"
        correct_count = round(acc * QUESTIONS_PER_POSITION)
        rows.append(
            {
                "position": pos,
                "accuracy": acc,
                "accuracy_pct": acc * 100.0,
                "n": QUESTIONS_PER_POSITION,
                "correct": correct_count,
                "incorrect": QUESTIONS_PER_POSITION - correct_count,
                "zone": zone,
            }
        )
    return pd.DataFrame(rows)


def get_mitigations_df() -> pd.DataFrame:
    """Return Dataset B (Production Mitigations) as a DataFrame."""
    df = pd.DataFrame(MITIGATION_VARIANTS_RAW)
    df["accuracy_pct"] = df["accuracy"] * 100.0
    df["n"] = PRODUCTION_QUESTION_COUNT
    return df
