"""Statistical confidence intervals and paired-design sensitivity analysis."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import math
import pandas as pd
from scipy import stats

from src.data import QUESTIONS_PER_POSITION, get_position_accuracy_df


Z_95 = 1.96


@dataclass(frozen=True)
class ConfidenceInterval:
    """95% confidence interval for a binomial proportion."""

    p: float
    n: int
    se: float
    margin_of_error: float
    lower: float
    upper: float
    lower_pct: float
    upper_pct: float


def compute_wald_ci(p: float, n: int = QUESTIONS_PER_POSITION, z: float = Z_95) -> ConfidenceInterval:
    """Compute approximate 95% Wald CI: p +/- 1.96 * sqrt(p(1-p)/n)."""
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    if not 0.0 <= p <= 1.0:
        raise ValueError("Proportion p must be between 0.0 and 1.0.")

    se = math.sqrt((p * (1.0 - p)) / n)
    moe = z * se
    lower = max(0.0, p - moe)
    upper = min(1.0, p + moe)
    return ConfidenceInterval(
        p=p,
        n=n,
        se=se,
        margin_of_error=moe,
        lower=lower,
        upper=upper,
        lower_pct=lower * 100.0,
        upper_pct=upper * 100.0,
    )


def compute_wilson_ci(p: float, n: int = QUESTIONS_PER_POSITION, z: float = Z_95) -> Dict[str, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return {
        "wilson_lower_pct": lower * 100.0,
        "wilson_upper_pct": upper * 100.0,
    }


def compute_position_confidence_intervals(df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Attach Wald and Wilson 95% confidence intervals to every position in Dataset A."""
    if df is None:
        df = get_position_accuracy_df().copy()
    else:
        df = df.copy()

    rows = []
    for _, row in df.iterrows():
        p = float(row["accuracy"])
        n = int(row["n"])
        wald = compute_wald_ci(p, n)
        wilson = compute_wilson_ci(p, n)
        rows.append(
            {
                **row.to_dict(),
                "se_pct": wald.se * 100.0,
                "moe_pct": wald.margin_of_error * 100.0,
                "ci_lower": wald.lower,
                "ci_upper": wald.upper,
                "ci_lower_pct": wald.lower_pct,
                "ci_upper_pct": wald.upper_pct,
                "ci_label": f"{wald.lower_pct:.1f}% – {wald.upper_pct:.1f}%",
                "wilson_lower_pct": wilson["wilson_lower_pct"],
                "wilson_upper_pct": wilson["wilson_upper_pct"],
            }
        )
    return pd.DataFrame(rows)


def compare_two_positions_independent(
    pos_a: int,
    pos_b: int,
    df: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """Compare two positions via independent two-proportion z-test (conservative reference only).

    Note: Because the same 100 questions are evaluated at each position, observations are paired.
    Independent-sample z-tests ignore within-question correlation and are shown only as a baseline.
    """
    ci_df = compute_position_confidence_intervals(df)
    row_a = ci_df.loc[ci_df["position"] == pos_a].iloc[0]
    row_b = ci_df.loc[ci_df["position"] == pos_b].iloc[0]

    p_a, n_a = float(row_a["accuracy"]), int(row_a["n"])
    p_b, n_b = float(row_b["accuracy"]), int(row_b["n"])
    diff = p_a - p_b

    pooled_p = (p_a * n_a + p_b * n_b) / (n_a + n_b)
    se_pooled = math.sqrt(pooled_p * (1.0 - pooled_p) * (1.0 / n_a + 1.0 / n_b))
    z_stat = diff / se_pooled if se_pooled > 0 else 0.0
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    intervals_overlap = not (
        float(row_a["ci_upper_pct"]) < float(row_b["ci_lower_pct"])
        or float(row_b["ci_upper_pct"]) < float(row_a["ci_lower_pct"])
    )

    return {
        "pos_a": pos_a,
        "pos_b": pos_b,
        "acc_a_pct": p_a * 100.0,
        "acc_b_pct": p_b * 100.0,
        "diff_pp": diff * 100.0,
        "ci_a": str(row_a["ci_label"]),
        "ci_b": str(row_b["ci_label"]),
        "intervals_overlap": intervals_overlap,
        "independent_z_stat": z_stat,
        "independent_p_value": p_value,
    }


def mcnemar_paired_sensitivity(
    pos_a: int,
    pos_b: int,
    df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute exact McNemar p-values across feasible discordant pair counts (b, c).

    In a paired experiment over the same N=100 questions:
    - b = questions correct at pos_a and wrong at pos_b
    - c = questions wrong at pos_a and correct at pos_b
    Marginals constrain: b - c = correct_a - correct_b, and b + c <= min(correct_a + wrong_b, ...).
    Because item-level pairing logs are absent from summary percentages, we sweep valid
    discordant scenarios from minimum possible disagreement to maximum feasible disagreement.
    """
    if df is None:
        df = get_position_accuracy_df()

    row_a = df.loc[df["position"] == pos_a].iloc[0]
    row_b = df.loc[df["position"] == pos_b].iloc[0]

    n = int(row_a["n"])
    corr_a = int(row_a["correct"])
    corr_b = int(row_b["correct"])

    # Ensure diff_sign = corr_a - corr_b
    delta = corr_a - corr_b
    min_b = max(0, delta)
    max_b = min(corr_a, n - corr_b)

    records: List[Dict[str, object]] = []
    for b in range(min_b, max_b + 1):
        c = b - delta
        if c < 0 or (b + c) > n:
            continue
        both_correct = corr_a - b
        both_wrong = n - corr_a - c
        if both_correct < 0 or both_wrong < 0:
            continue
        discordant_total = b + c
        if discordant_total == 0:
            p_val = 1.0
        else:
            # Exact two-sided binomial test on discordant pairs (equivalent to exact McNemar)
            p_val = float(stats.binomtest(b, n=discordant_total, p=0.5, alternative="two-sided").pvalue)
        records.append(
            {
                "b_a_only_correct": b,
                "c_b_only_correct": c,
                "discordant_pairs": discordant_total,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
                "mcnemar_exact_p": p_val,
                "below_0_05": p_val < 0.05,
            }
        )

    return pd.DataFrame(records)
