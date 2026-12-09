"""Analytical calculations for position accuracy, production weighting, and mitigation comparisons."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.data import (
    DEFAULT_PRODUCTION_POSITION_GROUPS,
    PositionGroupWeight,
    get_mitigations_df,
    get_position_accuracy_df,
)


@dataclass(frozen=True)
class PositionSummary:
    """Summary metrics derived strictly from Dataset A."""

    average_accuracy: float
    average_accuracy_pct: float
    best_position: int
    best_accuracy: float
    best_accuracy_pct: float
    worst_position: int
    worst_accuracy: float
    worst_accuracy_pct: float
    accuracy_gap: float
    accuracy_gap_pct_points: float
    quadratic_coeffs: List[float]
    quadratic_r2: float
    primacy_avg_pct: float
    middle_avg_pct: float
    recency_avg_pct: float


def compute_position_summary(df: Optional[pd.DataFrame] = None) -> PositionSummary:
    """Compute average, best/worst positions, gap, zone averages, and U-shaped quadratic fit."""
    if df is None:
        df = get_position_accuracy_df()

    avg_acc = float(df["accuracy"].mean())
    best_idx = int(df["accuracy"].idxmax())
    worst_idx = int(df["accuracy"].idxmin())

    best_pos = int(df.loc[best_idx, "position"])
    best_acc = float(df.loc[best_idx, "accuracy"])
    worst_pos = int(df.loc[worst_idx, "position"])
    worst_acc = float(df.loc[worst_idx, "accuracy"])
    gap = best_acc - worst_acc

    x = df["position"].to_numpy(dtype=float)
    y = df["accuracy_pct"].to_numpy(dtype=float)
    coeffs = np.polyfit(x, y, deg=2)
    y_pred = np.polyval(coeffs, x)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    primacy_avg = float(df[df["position"].isin([1, 2, 3])]["accuracy_pct"].mean())
    middle_avg = float(df[df["position"].isin([4, 5, 6, 7])]["accuracy_pct"].mean())
    recency_avg = float(df[df["position"].isin([8, 9, 10])]["accuracy_pct"].mean())

    return PositionSummary(
        average_accuracy=avg_acc,
        average_accuracy_pct=avg_acc * 100.0,
        best_position=best_pos,
        best_accuracy=best_acc,
        best_accuracy_pct=best_acc * 100.0,
        worst_position=worst_pos,
        worst_accuracy=worst_acc,
        worst_accuracy_pct=worst_acc * 100.0,
        accuracy_gap=gap,
        accuracy_gap_pct_points=gap * 100.0,
        quadratic_coeffs=[float(c) for c in coeffs],
        quadratic_r2=r2,
        primacy_avg_pct=primacy_avg,
        middle_avg_pct=middle_avg,
        recency_avg_pct=recency_avg,
    )


def compute_quadratic_trend_series(df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Return smooth and point-wise U-shaped quadratic fit values over positions 1..10."""
    if df is None:
        df = get_position_accuracy_df()
    summary = compute_position_summary(df)
    x_grid = np.linspace(1.0, 10.0, 91)
    y_grid = np.polyval(summary.quadratic_coeffs, x_grid)
    return pd.DataFrame({"position": x_grid, "trend_accuracy_pct": y_grid})


def compute_production_expected_accuracy(
    position_df: Optional[pd.DataFrame] = None,
    group_weights: Optional[List[PositionGroupWeight]] = None,
) -> Dict[str, object]:
    """Compute group averages and weighted expected accuracy from Dataset A and position probabilities.

    Formula: Expected Accuracy = Sum(Group Probability * Group Average Accuracy)
    """
    if position_df is None:
        position_df = get_position_accuracy_df()
    if group_weights is None:
        group_weights = DEFAULT_PRODUCTION_POSITION_GROUPS

    acc_by_pos = dict(zip(position_df["position"], position_df["accuracy"]))

    breakdown_rows = []
    total_weighted = 0.0
    total_prob = 0.0

    for grp in group_weights:
        pos_accs = [acc_by_pos[p] for p in grp.positions]
        group_avg = float(np.mean(pos_accs))
        weighted_contrib = grp.probability * group_avg
        total_weighted += weighted_contrib
        total_prob += grp.probability
        breakdown_rows.append(
            {
                "group": grp.label,
                "positions": ", ".join(str(p) for p in grp.positions),
                "probability": grp.probability,
                "probability_pct": grp.probability * 100.0,
                "group_avg_accuracy": group_avg,
                "group_avg_accuracy_pct": group_avg * 100.0,
                "weighted_contribution": weighted_contrib,
                "weighted_contribution_pct": weighted_contrib * 100.0,
            }
        )

    breakdown_df = pd.DataFrame(breakdown_rows)
    mitigations_df = get_mitigations_df()
    v0_accuracy = float(
        mitigations_df.loc[mitigations_df["variant"] == "V0", "accuracy"].iloc[0]
    )
    uniform_avg = float(position_df["accuracy"].mean())

    return {
        "breakdown_df": breakdown_df,
        "total_probability": total_prob,
        "expected_accuracy": total_weighted,
        "expected_accuracy_pct": total_weighted * 100.0,
        "v0_measured_accuracy": v0_accuracy,
        "v0_measured_accuracy_pct": v0_accuracy * 100.0,
        "uniform_average_accuracy": uniform_avg,
        "uniform_average_accuracy_pct": uniform_avg * 100.0,
        "gap_vs_v0_pp": (total_weighted - v0_accuracy) * 100.0,
        "gap_vs_uniform_pp": (total_weighted - uniform_avg) * 100.0,
    }


def compute_mitigation_comparison(df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Enrich Dataset B with percentage-point gains, relative improvements, and token reductions vs V0."""
    if df is None:
        df = get_mitigations_df().copy()
    else:
        df = df.copy()

    baseline_row = df.loc[df["variant"] == "V0"].iloc[0]
    base_acc = float(baseline_row["accuracy"])
    base_tokens = float(baseline_row["prompt_tokens"])

    df["pp_improvement"] = (df["accuracy"] - base_acc) * 100.0
    df["relative_improvement_pct"] = ((df["accuracy"] - base_acc) / base_acc) * 100.0
    df["token_savings_vs_v0"] = base_tokens - df["prompt_tokens"]
    df["token_reduction_pct"] = ((base_tokens - df["prompt_tokens"]) / base_tokens) * 100.0
    df["tokens_per_accuracy_pct"] = df["prompt_tokens"] / df["accuracy_pct"]
    return df
