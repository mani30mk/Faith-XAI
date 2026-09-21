import itertools
import numpy as np
import shap
from scipy.stats import spearmanr
from .preprocessing import FEATURE_NAMES, NUMERICAL_COLS, CATEGORICAL_COLS, preprocess_input
from .config import (
    DECISION_THRESHOLD, SCORE_THRESHOLD, TRUST_WEIGHTS, TRUST_THRESHOLDS,
    CF_CONFIG, METRIC_VERSION, SHAP_CONFIG, logger
)

def deletion_curve(model, x, feature_order, background_mean):
    scores = []
    x = x.copy()
    
    for feat in feature_order:
        idx = FEATURE_NAMES.index(feat)
        x[0, idx] = background_mean[idx]
        score = model.predict(x, verbose=0)[0][0]
        scores.append(score)
        logger.debug(f"   [Deletion] Removed: {feat:<25} | New Score: {score:.4f}")

    return scores

def insertion_curve(model, x, feature_order):
    scores = []
    x_masked = np.zeros_like(x) # Zero baseline for insertion
    
    for feat in feature_order:
        idx = FEATURE_NAMES.index(feat)
        x_masked[0, idx] = x[0, idx]
        score = model.predict(x_masked, verbose=0)[0][0]
        scores.append(score)
        logger.debug(f"   [Insertion] Added:  {feat:<25} | New Score: {score:.4f}")

    return scores

def compute_sensitivity(model, explainer, x, sigma=0.01, runs=10, nsamples=200, random_seed=42):
    """
    V1 robustness: max L2 distance between original and noisy SHAP vectors.
    Only numerical features are perturbed to preserve categorical semantic validity.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    base = explainer.shap_values(x, nsamples=nsamples, silent=True)[0]
    if isinstance(base, (list, np.ndarray)) and len(base.shape) > 0:
        base = base[0] if len(base.shape) > 1 else base

    # Perturb ONLY numerical features to avoid invalid fractional categorical labels
    num_indices = [FEATURE_NAMES.index(c) for c in NUMERICAL_COLS if c in FEATURE_NAMES]

    max_diff = 0.0
    for _ in range(runs):
        x_noisy = x.copy()
        noise = np.random.normal(0, sigma, size=len(num_indices))
        x_noisy[0, num_indices] += noise

        shap_noisy = explainer.shap_values(x_noisy, nsamples=nsamples, silent=True)[0]
        if len(shap_noisy.shape) > 1:
            shap_noisy = shap_noisy[0]

        diff = float(np.linalg.norm(base - shap_noisy))
        max_diff = max(max_diff, diff)

    return max_diff


def _shap_ranking(shap_vals):
    """Return feature indices ranked by absolute SHAP value (descending)."""
    return np.argsort(-np.abs(shap_vals))


def _safe_shap_values(explainer, x, nsamples=200):
    """Extract 1-D SHAP vector, handling nested shapes."""
    vals = explainer.shap_values(x, nsamples=nsamples, silent=True)[0]
    if hasattr(vals, 'shape') and len(vals.shape) > 1:
        vals = vals[0]
    return np.asarray(vals, dtype=np.float64)


def compute_robustness_v2(model, explainer, x, sigma=0.01, runs=10,
                          nsamples=200, random_seed=42):
    """
    V2 scale-free robustness via Spearman rank correlation.

    1. Seed explainer -> deterministic base SHAP rankings
    2. For each noisy perturbation (numerical features only):
       - Seed explainer -> deterministic noisy SHAP rankings
       - Spearman rank correlation with base rankings
    3. Noise ceiling: two unseeded runs on same input -> Spearman
    4. robustness = clip(min_corr / noise_ceiling, 0, 1)

    Returns dict with robustness score and diagnostics.
    """
    num_indices = [FEATURE_NAMES.index(c) for c in NUMERICAL_COLS if c in FEATURE_NAMES]

    # --- Base SHAP (seeded) ---
    np.random.seed(random_seed)
    base_shap = _safe_shap_values(explainer, x, nsamples=nsamples)
    base_rank = _shap_ranking(base_shap)

    # --- Noise ceiling: two unseeded runs on same unperturbed input ---
    floor_shap_1 = _safe_shap_values(explainer, x, nsamples=nsamples)
    floor_shap_2 = _safe_shap_values(explainer, x, nsamples=nsamples)
    floor_rank_1 = _shap_ranking(floor_shap_1)
    floor_rank_2 = _shap_ranking(floor_shap_2)
    noise_ceiling = float(spearmanr(floor_rank_1, floor_rank_2).statistic)
    # Clamp pathological cases (very few features -> might get NaN)
    if np.isnan(noise_ceiling) or noise_ceiling < 0.01:
        noise_ceiling = 1.0  # assume perfect ceiling if measurement fails

    # --- Perturbation runs (seeded for each) ---
    all_corrs = []
    for i in range(runs):
        x_noisy = x.copy()
        np.random.seed(random_seed + 1000 + i)  # deterministic perturbation
        noise = np.random.normal(0, sigma, size=len(num_indices))
        x_noisy[0, num_indices] += noise

        np.random.seed(random_seed)  # same SHAP seed as base
        noisy_shap = _safe_shap_values(explainer, x_noisy, nsamples=nsamples)
        noisy_rank = _shap_ranking(noisy_shap)

        corr = float(spearmanr(base_rank, noisy_rank).statistic)
        if np.isnan(corr):
            corr = 0.0
        all_corrs.append(corr)

    raw_min_corr = float(np.min(all_corrs))
    raw_mean_corr = float(np.mean(all_corrs))

    # Normalize by noise ceiling
    robustness = float(np.clip(raw_min_corr / noise_ceiling, 0.0, 1.0))

    return {
        "robustness": robustness,
        "raw_min_corr": round(raw_min_corr, 4),
        "raw_mean_corr": round(raw_mean_corr, 4),
        "noise_ceiling": round(noise_ceiling, 4),
        "all_corrs": [round(c, 4) for c in all_corrs],
    }


# Combinations cache for v3 exhaustive combinatorial evaluation
_COMBOS_K3 = None
_COMBOS_K5 = None

def _get_combos(k):
    global _COMBOS_K3, _COMBOS_K5
    n_feats = len(FEATURE_NAMES)
    if k == 3:
        if _COMBOS_K3 is None:
            _COMBOS_K3 = list(itertools.combinations(range(n_feats), 3))
        return _COMBOS_K3
    elif k == 5:
        if _COMBOS_K5 is None:
            _COMBOS_K5 = list(itertools.combinations(range(n_feats), 5))
        return _COMBOS_K5
    return list(itertools.combinations(range(n_feats), k))


def compute_faithfulness_v3(model, x, shap_vals, background_mean,
                            k_list=(3, 5), threshold=None, global_importance=None):
    """
    v3 Faithfulness:
    - Exhaustive Oracle over all C(15, k) subsets (batched predict).
    - Signed prediction drop: sign(p0 - threshold) * (p0 - pk).
    - Primary Faithfulness: Percentile rank of SHAP top-k among all C(15, k) subsets.
    - Secondary Faithfulness: Oracle ratio (drop_SHAP / drop_oracle), guarded and unclipped.
    - Global-ranking baseline comparison.
    """
    if threshold is None:
        threshold = SCORE_THRESHOLD

    p0 = float(model(x, training=False).numpy()[0, 0])
    sign = 1.0 if p0 >= threshold else -1.0
    abs_shap = np.abs(shap_vals)
    real_rank = np.argsort(-abs_shap)

    results = {}
    for k in k_list:
        combos = _get_combos(k)
        m = len(combos)
        combo_map = {tuple(sorted(c)): i for i, c in enumerate(combos)}

        X_batch = np.repeat(x, m, axis=0)
        for i, subset in enumerate(combos):
            X_batch[i, list(subset)] = background_mean[list(subset)]

        p_masked = model(X_batch, training=False).numpy().reshape(-1)
        all_drops = sign * (p0 - p_masked)
        drop_oracle = float(np.max(all_drops))
        drop_random_mean = float(np.mean(all_drops))

        # Real SHAP top-k
        real_topk = tuple(sorted(real_rank[:k]))
        drop_real = float(all_drops[combo_map[real_topk]])

        # Percentile rank (fraction of all subsets with signed drop <= drop_real)
        pct_real = float(np.sum(all_drops <= drop_real) / m)

        # Oracle ratio (guarded against divide-by-near-zero, unclipped)
        denom = drop_oracle if abs(drop_oracle) > 1e-7 else 1e-7
        ratio_real = float(drop_real / denom)

        # Global ranking baseline
        drop_global = None
        pct_global = None
        if global_importance is not None:
            glob_rank = np.argsort(-global_importance)
            glob_topk = tuple(sorted(glob_rank[:k]))
            drop_global = float(all_drops[combo_map[glob_topk]])
            pct_global = float(np.sum(all_drops <= drop_global) / m)

        results[f"k_{k}"] = {
            "drop_shap": round(drop_real, 4),
            "drop_oracle": round(drop_oracle, 4),
            "drop_random_mean": round(drop_random_mean, 4),
            "drop_global": round(drop_global, 4) if drop_global is not None else None,
            "percentile_rank": round(pct_real, 4),
            "percentile_global": round(pct_global, 4) if pct_global is not None else None,
            "oracle_ratio": round(ratio_real, 4),
            "oracle_bound_satisfied": bool(drop_oracle >= drop_real - 1e-7),
            "beats_random": bool(drop_real > drop_random_mean),
        }

    primary_faith = float(np.mean([results[f"k_{k}"]["percentile_rank"] for k in k_list]))
    mean_oracle_ratio = float(np.mean([results[f"k_{k}"]["oracle_ratio"] for k in k_list]))

    results["primary_faithfulness"] = round(primary_faith, 4)
    results["mean_oracle_ratio"] = round(mean_oracle_ratio, 4)
    return results


def compute_robustness_v3(model, explainer, x, sigma=0.01, runs=10,
                          nsamples=1000, random_seed=42):
    """
    v3 Robustness:
    - Equal blend of mean top-3 overlap and mean Spearman rank correlation.
    - Consistently seeded across runs.
    - Robustness = 0.5 * mean_overlap + 0.5 * max(0.0, mean_spearman).
    """
    num_indices = [FEATURE_NAMES.index(c) for c in NUMERICAL_COLS if c in FEATURE_NAMES]

    # Base SHAP (seeded)
    np.random.seed(random_seed)
    base_shap = _safe_shap_values(explainer, x, nsamples=nsamples)
    base_rank = _shap_ranking(base_shap)
    base_top3 = set(base_rank[:3].tolist())

    corrs = []
    overlaps = []

    for i in range(runs):
        x_noisy = x.copy()
        if sigma > 0.0:
            np.random.seed(random_seed + 1000 + i)
            noise = np.random.normal(0, sigma, size=len(num_indices))
            x_noisy[0, num_indices] += noise

        np.random.seed(random_seed)
        noisy_shap = _safe_shap_values(explainer, x_noisy, nsamples=nsamples)
        noisy_rank = _shap_ranking(noisy_shap)

        corr = float(spearmanr(base_rank, noisy_rank).statistic)
        if np.isnan(corr):
            corr = 0.0
        corrs.append(corr)

        noisy_top3 = set(noisy_rank[:3].tolist())
        overlaps.append(len(base_top3 & noisy_top3) / 3.0)

    mean_sp = float(np.mean(corrs))
    mean_ov = float(np.mean(overlaps))
    robustness = 0.5 * mean_ov + 0.5 * max(0.0, mean_sp)

    return {
        "robustness": round(robustness, 4),
        "mean_spearman": round(mean_sp, 4),
        "mean_overlap": round(mean_ov, 4),
        "all_corrs": [round(c, 4) for c in corrs],
        "all_overlaps": [round(o, 4) for o in overlaps],
    }


def compute_faithfulness(auc_shap, auc_random=None, version=None):
    """
    v1: 1 - normalize(auc_shap, 0, 1)  (absolute, no baseline)
    v2: clip((auc_random - auc_shap) / auc_random, 0, 1)  (relative to random)
    """
    if version is None:
        version = METRIC_VERSION
    if version == "v2" and auc_random is not None:
        if auc_random < 1e-9:
            return 0.0
        return float(np.clip((auc_random - auc_shap) / auc_random, 0.0, 1.0))
    return float(1 - normalize(auc_shap, 0, 1))


def normalize(value, min_val, max_val):
    return np.clip((value - min_val) / (max_val - min_val), 0, 1)


def compute_trust_score(auc_del=None, sensitivity=None, auc_random=None,
                        robustness_v2=None, weights=None, thresholds=None,
                        version=None, faithfulness_v3=None, robustness_v3=None,
                        cutoffs=None):
    """
    Computes the overall trust score from faithfulness and robustness.

    v1 (default when METRIC_VERSION="v1"):
        faithfulness = 1 - auc_del
        robustness   = 1 - clip(sensitivity, 0, 1)
    v2 (default when METRIC_VERSION="v2"):
        faithfulness = (auc_random - auc_del) / auc_random
        robustness   = pre-computed rank-correlation score (robustness_v2)
    v3 (when METRIC_VERSION="v3"):
        faithfulness = percentile rank of SHAP top-k among all C(15, k) subsets
        robustness   = 0.5 * mean_overlap + 0.5 * mean_spearman
        label        = empirically assigned from negative control cutoffs (no arbitrary label)
    """
    if version is None:
        version = METRIC_VERSION
    if weights is None:
        weights = TRUST_WEIGHTS
    if thresholds is None:
        thresholds = TRUST_THRESHOLDS

    if version == "v3":
        faithfulness = float(faithfulness_v3) if faithfulness_v3 is not None else 0.0
        robustness = float(robustness_v3) if robustness_v3 is not None else 0.0
        trust = 0.5 * faithfulness + 0.5 * robustness

        # "No combined label until cut-offs are set from the shuffled/reversed controls."
        if cutoffs is not None and "faithfulness" in cutoffs and "robustness" in cutoffs:
            f_pass = faithfulness >= cutoffs["faithfulness"]
            r_pass = robustness >= cutoffs["robustness"]
            label = "HIGH TRUST" if (f_pass and r_pass) else "LOW TRUST"
        else:
            label = "NO COMBINED LABEL (AWAITING EMPIRICAL CUTOFFS)"

        return {
            "trust_score": round(trust, 4),
            "faithfulness_score": round(faithfulness, 4),
            "robustness_score": round(robustness, 4),
            "trust_label": label
        }

    if version == "v2" and auc_random is not None and robustness_v2 is not None:
        faithfulness = compute_faithfulness(auc_del, auc_random, version="v2")
        robustness = float(np.clip(robustness_v2, 0.0, 1.0))
    else:
        # v1 fallback
        if auc_del is not None:
            faithfulness = float(1 - normalize(auc_del, 0, 1))
        else:
            faithfulness = 0.0
        if sensitivity is not None:
            robustness = float(1 - normalize(sensitivity, 0, 1.0))
        else:
            robustness = 0.0

    w_f = weights.get("faithfulness", 0.5)
    w_r = weights.get("robustness", 0.5)
    trust = w_f * faithfulness + w_r * robustness

    high_thresh = thresholds.get("HIGH", 0.8)
    med_thresh = thresholds.get("MEDIUM", 0.6)
    label = "HIGH TRUST" if trust >= high_thresh else "MEDIUM TRUST" if trust >= med_thresh else "LOW TRUST"

    return {
        "trust_score": float(trust),
        "faithfulness_score": float(faithfulness),
        "robustness_score": float(robustness),
        "trust_label": label
    }

def generate_counterfactuals(
    user_input,
    model,
    scaler,
    label_encoders,
    imputer_num,
    imputer_cat,
    threshold=DECISION_THRESHOLD
):
    """
    Actionability: Search for changes to flip High Risk -> Low Risk
    Incorporates caps and keeps dependent loan fields consistent.
    """
    cf_results = []
    step = CF_CONFIG.get("step", 0.1)
    max_income_inc = CF_CONFIG.get("max_income_increase", 0.5)
    max_credit_dec = CF_CONFIG.get("max_credit_decrease", 0.5)
    min_credit_floor = CF_CONFIG.get("min_credit_floor", 1000.0)
    
    # 1. Income Increase Search (capped at max_income_increase, e.g. +50%)
    if "AMT_INCOME_TOTAL" in user_input:
        temp_input = user_input.copy()
        original_income = float(temp_input["AMT_INCOME_TOTAL"])
        num_steps = int(round(max_income_inc / step))
        
        for i in range(1, num_steps + 1): 
            pct = round(step * i, 2)
            new_income = original_income * (1 + pct)
            temp_input["AMT_INCOME_TOTAL"] = new_income
            
            x_cf = preprocess_input(
                temp_input, scaler, label_encoders, imputer_num, imputer_cat
            )
            prob = float(model.predict(x_cf, verbose=0)[0][0])
            
            if prob < threshold:
                cf_results.append(
                    f"Increase Income to {new_income:.0f} (+{int(pct*100)}%) -> New Risk Score: {prob:.2f}"
                )
                break

    # 2. Credit Amount Reduction Search with Dependent Field Scaling (AMT_ANNUITY, AMT_GOODS_PRICE)
    if "AMT_CREDIT" in user_input:
        temp_input = user_input.copy()
        original_credit = float(temp_input["AMT_CREDIT"])
        original_annuity = float(temp_input.get("AMT_ANNUITY", 0.0))
        original_goods = float(temp_input.get("AMT_GOODS_PRICE", 0.0))
        num_steps = int(round(max_credit_dec / step))
        
        for i in range(1, num_steps + 1):
            pct = round(step * i, 2)
            factor = 1.0 - pct
            new_credit = max(original_credit * factor, min_credit_floor)
            temp_input["AMT_CREDIT"] = new_credit
            
            # Co-scale dependent fields proportionally
            if original_annuity > 0:
                temp_input["AMT_ANNUITY"] = max(original_annuity * factor, 0.0)
            if original_goods > 0:
                temp_input["AMT_GOODS_PRICE"] = max(original_goods * factor, 0.0)
             
            x_cf = preprocess_input(
                temp_input, scaler, label_encoders, imputer_num, imputer_cat
            )
            prob = float(model.predict(x_cf, verbose=0)[0][0])
            
            if prob < threshold:
                cf_results.append(
                    f"Reduce Loan Amount to {new_credit:.0f} (-{int(pct*100)}%) -> New Risk Score: {prob:.2f}"
                )
                break
                
    if not cf_results:
        return ["No simple changes found to reverse the decision."]
    
    return cf_results



