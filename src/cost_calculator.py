"""Monthly and annual input token cost modeling for RAG mitigation variants."""

from typing import Dict, Optional
import pandas as pd

from src.analysis import compute_mitigation_comparison
from src.data import (
    DEFAULT_INPUT_TOKEN_PRICE_INR_PER_M,
    DEFAULT_MONTHLY_QUESTIONS,
)


def calculate_monthly_input_cost(
    monthly_questions: int,
    avg_prompt_tokens: float,
    price_per_million_inr: float,
) -> float:
    """Compute monthly LLM input-token cost in INR."""
    if monthly_questions < 0 or avg_prompt_tokens < 0 or price_per_million_inr < 0:
        raise ValueError("Cost inputs must be non-negative.")
    total_tokens = monthly_questions * avg_prompt_tokens
    return (total_tokens / 1_000_000.0) * price_per_million_inr


def compute_variant_costs(
    monthly_questions: int = DEFAULT_MONTHLY_QUESTIONS,
    price_per_million_inr: float = DEFAULT_INPUT_TOKEN_PRICE_INR_PER_M,
    custom_tokens_override: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Calculate monthly and annual input token costs and savings vs V0 for all variants."""
    df = compute_mitigation_comparison().copy()

    if custom_tokens_override:
        for variant, tokens in custom_tokens_override.items():
            df.loc[df["variant"] == variant, "prompt_tokens"] = float(tokens)

    base_tokens = float(df.loc[df["variant"] == "V0", "prompt_tokens"].iloc[0])
    df["token_savings_vs_v0"] = base_tokens - df["prompt_tokens"]
    df["token_reduction_pct"] = (
        ((base_tokens - df["prompt_tokens"]) / base_tokens) * 100.0
        if base_tokens > 0
        else 0.0
    )

    df["monthly_tokens"] = monthly_questions * df["prompt_tokens"]
    df["monthly_tokens_millions"] = df["monthly_tokens"] / 1_000_000.0
    df["monthly_cost_inr"] = df["prompt_tokens"].apply(
        lambda t: calculate_monthly_input_cost(
            monthly_questions=monthly_questions,
            avg_prompt_tokens=float(t),
            price_per_million_inr=price_per_million_inr,
        )
    )
    df["annual_cost_inr"] = df["monthly_cost_inr"] * 12.0

    v0_cost = float(df.loc[df["variant"] == "V0", "monthly_cost_inr"].iloc[0])
    df["monthly_savings_vs_v0_inr"] = v0_cost - df["monthly_cost_inr"]
    df["annual_savings_vs_v0_inr"] = df["monthly_savings_vs_v0_inr"] * 12.0
    df["cost_reduction_pct"] = (
        (df["monthly_savings_vs_v0_inr"] / v0_cost) * 100.0 if v0_cost > 0 else 0.0
    )

    # Cost per 1,000 accurate answers
    df["monthly_correct_answers"] = monthly_questions * df["accuracy"]
    df["cost_per_1k_correct_inr"] = (
        df["monthly_cost_inr"] / (df["monthly_correct_answers"] / 1000.0)
    )
    return df
