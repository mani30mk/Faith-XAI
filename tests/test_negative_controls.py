"""
tests/test_negative_controls.py
Verification suite for negative controls, combinatorial oracle bounds,
determinism controls, and statistical validity properties.

Contains:
1. Fast synthetic-input tests for CI (runs in <1s, no external artifacts needed).
2. Cohort validation tests (@pytest.mark.slow) asserting per-applicant bounds
   and aggregate properties across all 100 applicants.
"""

import os
import json
import pytest
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_JSON = os.path.join(PROJECT_ROOT, "reports", "validity_checks_v3.json")


# =====================================================================
# FAST SYNTHETIC-INPUT TESTS (FOR CI)
# =====================================================================

def test_synthetic_signed_drop_logic():
    """
    Tests that signed drop correctly handles High Risk (risk reduction is positive)
    and Low Risk (protective feature loss / risk rise is positive).
    """
    threshold = 0.51

    # High Risk scenario: initial risk 0.75, dropping to 0.40 after removing risk features
    p0_high = 0.75
    pk_high = 0.40
    sign_high = 1.0 if p0_high >= threshold else -1.0
    drop_high = sign_high * (p0_high - pk_high)
    assert drop_high > 0, "High Risk: drop should be positive when risk decreases"

    # Low Risk scenario: initial risk 0.20, rising to 0.45 after removing protective features
    p0_low = 0.20
    pk_low = 0.45
    sign_low = 1.0 if p0_low >= threshold else -1.0
    drop_low = sign_low * (p0_low - pk_low)
    assert drop_low > 0, "Low Risk: drop should be positive when risk increases toward population mean"


def test_synthetic_oracle_bound_definition():
    """
    Asserts that the combinatorial oracle is by definition greater than or equal
    to any evaluated subset.
    """
    np.random.seed(42)
    subsets_drops = np.random.uniform(-0.1, 0.4, size=455)
    shap_drop = float(subsets_drops[10])  # Arbitrary subset
    oracle_drop = float(np.max(subsets_drops))
    assert oracle_drop >= shap_drop


def test_synthetic_robustness_sigma_zero_identity():
    """
    Asserts that with zero noise (sigma=0), top-3 overlap and Spearman rank correlation
    are strictly 1.0.
    """
    from scipy.stats import spearmanr
    base_rank = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
    noisy_rank = base_rank.copy()  # No noise

    top3_base = set(base_rank[:3].tolist())
    top3_noisy = set(noisy_rank[:3].tolist())
    overlap = len(top3_base & top3_noisy) / 3.0
    corr = float(spearmanr(base_rank, noisy_rank).statistic)

    assert overlap == 1.0
    assert corr == 1.0
    rob_v3 = 0.5 * overlap + 0.5 * corr
    assert rob_v3 == 1.0


def test_synthetic_percentile_rank_bounds():
    """
    Asserts that percentile rank is bounded in [0.0, 1.0].
    """
    all_drops = np.array([0.05, 0.10, 0.15, 0.20, 0.25])
    drop_real = 0.20
    pct = float(np.sum(all_drops <= drop_real) / len(all_drops))
    assert 0.0 <= pct <= 1.0
    assert pct == 0.8  # 4 out of 5


# =====================================================================
# COHORT VALIDATION TESTS (@pytest.mark.slow)
# =====================================================================

cohort_available = pytest.mark.skipif(
    not os.path.exists(ARTIFACT_JSON),
    reason="Artifact reports/validity_checks_v3.json not found. Run audit_scratch/run_v3_evaluation.py first."
)


@pytest.fixture(scope="module")
def v3_data():
    if not os.path.exists(ARTIFACT_JSON):
        pytest.skip("reports/validity_checks_v3.json not found")
    with open(ARTIFACT_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


@cohort_available
@pytest.mark.slow
def test_cohort_per_applicant_oracle_bound(v3_data):
    """
    Must pass on ALL 100 applicants individually:
    The combinatorial oracle drop MUST be >= Real SHAP drop for both k=3 and k=5.
    """
    records = v3_data["records"]
    assert len(records) == 100, f"Expected 100 applicants, got {len(records)}"

    for i, rec in enumerate(records):
        res = rec["v3"]
        assert res["k_3"]["oracle_bound_satisfied"], (
            f"Applicant {i} (idx={rec['test_idx']}) failed k=3 oracle bound: "
            f"drop_real={res['k_3']['drop_real']} > drop_oracle={res['k_3']['drop_oracle']}"
        )
        assert res["k_5"]["oracle_bound_satisfied"], (
            f"Applicant {i} (idx={rec['test_idx']}) failed k=5 oracle bound: "
            f"drop_real={res['k_5']['drop_real']} > drop_oracle={res['k_5']['drop_oracle']}"
        )


@cohort_available
@pytest.mark.slow
def test_cohort_per_applicant_sigma0_determinism(v3_data):
    """
    Must pass on ALL applicants in the robustness sweep:
    Zero perturbation (sigma=0) must produce exact Spearman = 1.000 and Overlap = 1.000.
    """
    rob_records = v3_data["robustness_v3"]["records"]
    assert len(rob_records) >= 30, f"Expected >=30 applicants, got {len(rob_records)}"

    for i, rec in enumerate(rob_records):
        s0 = rec["sigma_0.0"]
        assert s0["mean_spearman"] == 1.0, (
            f"Applicant {i} (idx={rec['test_idx']}) failed sigma=0 Spearman determinism: {s0['mean_spearman']}"
        )
        assert s0["mean_overlap"] == 1.0, (
            f"Applicant {i} (idx={rec['test_idx']}) failed sigma=0 Overlap determinism: {s0['mean_overlap']}"
        )


@cohort_available
@pytest.mark.slow
def test_cohort_aggregate_beats_random(v3_data):
    """
    Aggregate property: >= 70% of applicants must beat the random combinatorial baseline.
    """
    stats = v3_data["faithfulness_v3"]["statistical_tests"]
    assert stats["beats_random_k3_pct"] >= 70, (
        f"k=3 beats random rate is {stats['beats_random_k3_pct']}%, expected >= 70%"
    )
    assert stats["beats_random_k5_pct"] >= 70, (
        f"k=5 beats random rate is {stats['beats_random_k5_pct']}%, expected >= 70%"
    )


@cohort_available
@pytest.mark.slow
def test_cohort_aggregate_wilcoxon_significance(v3_data):
    """
    Aggregate property: Paired Wilcoxon signed-rank test between Real SHAP drop
    and Random drop must be statistically significant at p < 0.01.
    """
    stats = v3_data["faithfulness_v3"]["statistical_tests"]
    assert stats["wilcoxon_k3_vs_rand_p"] < 0.01, (
        f"k=3 Wilcoxon p-value is {stats['wilcoxon_k3_vs_rand_p']}, expected < 0.01"
    )
    assert stats["wilcoxon_k5_vs_rand_p"] < 0.01, (
        f"k=5 Wilcoxon p-value is {stats['wilcoxon_k5_vs_rand_p']}, expected < 0.01"
    )


@cohort_available
@pytest.mark.slow
def test_cohort_aggregate_median_percentile(v3_data):
    """
    Aggregate property: Median primary faithfulness must exceed 0.70,
    and significantly outperform the shuffled null baseline (~0.50).
    """
    faith_all = v3_data["faithfulness_v3"]["all"]
    baselines = v3_data["faithfulness_v3"]["baselines"]

    assert faith_all["median_percentile_rank"] >= 0.70, (
        f"Median percentile rank is {faith_all['median_percentile_rank']}, expected >= 0.70"
    )
    assert faith_all["mean_percentile_rank"] > baselines["shuffled_mean_percentile"], (
        f"Real mean percentile ({faith_all['mean_percentile_rank']}) did not exceed shuffled ({baselines['shuffled_mean_percentile']})"
    )
