"""Unit tests validating all case-study calculations against specification benchmarks."""

import pytest

from src.analysis import (
    compute_mitigation_comparison,
    compute_position_summary,
    compute_production_expected_accuracy,
)
from src.cost_calculator import compute_variant_costs
from src.data import get_mitigations_df, get_position_accuracy_df
from src.simulator import build_prompt_arrangement, get_simulated_position_estimate
from src.statistics import (
    compare_two_positions_independent,
    compute_position_confidence_intervals,
    compute_wald_ci,
    mcnemar_paired_sensitivity,
)


def test_position_dataset_integrity() -> None:
    df = get_position_accuracy_df()
    assert len(df) == 10
    assert df["position"].tolist() == list(range(1, 11))
    assert (df["n"] == 100).all()


def test_position_summary_metrics() -> None:
    summary = compute_position_summary()
    assert summary.average_accuracy_pct == pytest.approx(75.6, abs=1e-6)
    assert summary.best_position == 1
    assert summary.best_accuracy_pct == pytest.approx(88.0, abs=1e-6)
    assert summary.worst_position == 6
    assert summary.worst_accuracy_pct == pytest.approx(64.0, abs=1e-6)
    assert summary.accuracy_gap_pct_points == pytest.approx(24.0, abs=1e-6)
    # Quadratic coefficient a > 0 confirms U-shaped curve
    assert summary.quadratic_coeffs[0] > 0.0
    assert summary.quadratic_r2 > 0.90


def test_production_weighted_expected_accuracy() -> None:
    res = compute_production_expected_accuracy()
    breakdown = res["breakdown_df"]
    assert res["total_probability"] == pytest.approx(1.0, abs=1e-9)
    # Exact derivation:
    # 0.45 * 88.0 + 0.25 * 80.5 + 0.20 * 67.0 + 0.10 * 79.6666667 = 81.0916667%
    assert breakdown.loc[0, "group_avg_accuracy_pct"] == pytest.approx(88.0, abs=1e-6)
    assert breakdown.loc[1, "group_avg_accuracy_pct"] == pytest.approx(80.5, abs=1e-6)
    assert breakdown.loc[2, "group_avg_accuracy_pct"] == pytest.approx(67.0, abs=1e-6)
    assert breakdown.loc[3, "group_avg_accuracy_pct"] == pytest.approx(79.666667, abs=1e-4)
    assert res["expected_accuracy_pct"] == pytest.approx(81.091667, abs=1e-4)
    assert res["v0_measured_accuracy_pct"] == pytest.approx(79.0, abs=1e-6)
    assert res["uniform_average_accuracy_pct"] == pytest.approx(75.6, abs=1e-6)


def test_wald_confidence_interval_position_6() -> None:
    ci6 = compute_wald_ci(p=0.64, n=100)
    assert ci6.lower_pct == pytest.approx(54.592, abs=0.05)
    assert ci6.upper_pct == pytest.approx(73.408, abs=0.05)

    ci_df = compute_position_confidence_intervals()
    row6 = ci_df.loc[ci_df["position"] == 6].iloc[0]
    assert row6["ci_lower_pct"] == pytest.approx(54.6, abs=0.1)
    assert row6["ci_upper_pct"] == pytest.approx(73.4, abs=0.1)


def test_statistical_comparisons() -> None:
    comp_5_7 = compare_two_positions_independent(5, 7)
    assert comp_5_7["diff_pp"] == pytest.approx(-2.0, abs=1e-6)
    assert comp_5_7["intervals_overlap"] is True

    comp_1_6 = compare_two_positions_independent(1, 6)
    assert comp_1_6["diff_pp"] == pytest.approx(24.0, abs=1e-6)
    assert comp_1_6["intervals_overlap"] is False

    sens = mcnemar_paired_sensitivity(1, 6)
    assert not sens.empty
    assert (sens["b_a_only_correct"] - sens["c_b_only_correct"] == 24).all()


def test_mitigation_gains_and_token_reductions() -> None:
    df = compute_mitigation_comparison(get_mitigations_df())
    by_var = df.set_index("variant")

    assert by_var.loc["V0", "pp_improvement"] == pytest.approx(0.0, abs=1e-6)
    assert by_var.loc["V1", "pp_improvement"] == pytest.approx(4.0, abs=1e-6)
    assert by_var.loc["V2", "pp_improvement"] == pytest.approx(2.0, abs=1e-6)
    assert by_var.loc["V3", "pp_improvement"] == pytest.approx(6.0, abs=1e-6)

    assert by_var.loc["V1", "relative_improvement_pct"] == pytest.approx((4.0 / 79.0) * 100.0, abs=1e-4)
    assert by_var.loc["V2", "relative_improvement_pct"] == pytest.approx((2.0 / 79.0) * 100.0, abs=1e-4)
    assert by_var.loc["V3", "relative_improvement_pct"] == pytest.approx((6.0 / 79.0) * 100.0, abs=1e-4)

    assert by_var.loc["V0", "token_reduction_pct"] == pytest.approx(0.0, abs=1e-6)
    assert by_var.loc["V1", "token_reduction_pct"] == pytest.approx(60.0, abs=1e-6)
    assert by_var.loc["V2", "token_reduction_pct"] == pytest.approx(0.0, abs=1e-6)
    assert by_var.loc["V3", "token_reduction_pct"] == pytest.approx(57.5, abs=1e-6)


def test_token_cost_defaults() -> None:
    cost_df = compute_variant_costs()
    by_var = cost_df.set_index("variant")

    assert by_var.loc["V0", "monthly_cost_inr"] == pytest.approx(5400.0, abs=1e-6)
    assert by_var.loc["V1", "monthly_cost_inr"] == pytest.approx(2160.0, abs=1e-6)
    assert by_var.loc["V2", "monthly_cost_inr"] == pytest.approx(5400.0, abs=1e-6)
    assert by_var.loc["V3", "monthly_cost_inr"] == pytest.approx(2295.0, abs=1e-6)

    assert by_var.loc["V3", "monthly_savings_vs_v0_inr"] == pytest.approx(3105.0, abs=1e-6)


def test_simulator_arrangement_and_estimates() -> None:
    arranged = build_prompt_arrangement(gold_position=6)
    assert len(arranged) == 10
    gold_slots = [c for c in arranged if c["is_gold"]]
    assert len(gold_slots) == 1
    assert gold_slots[0]["position"] == 6

    est = get_simulated_position_estimate(6)
    assert est["expected_accuracy_pct"] == pytest.approx(64.0, abs=1e-6)
    assert "Historical dataset-based estimate" in est["estimate_disclaimer"]
