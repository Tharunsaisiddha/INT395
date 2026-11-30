"""
Standardized Metrics & Uncertainty Engine (Single Source of Truth).
Computes deterministic classification, calibration, and bootstrap interval metrics.
"""

import numpy as np
from scipy.stats import norm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Computes full suite of binary classification and probability error metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    roc = float(roc_auc_score(y_true, y_prob)) if (n_pos > 0 and n_neg > 0) else 0.0
    pr = float(average_precision_score(y_true, y_prob)) if n_pos > 0 else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    mse = float(mean_squared_error(y_true, y_prob))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_prob))

    ece = compute_ece(y_true, y_prob, n_bins=10)

    return {
        "n_samples": int(len(y_true)),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "prevalence": float(n_pos / len(y_true)) if len(y_true) > 0 else 0.0,
        "threshold": float(threshold),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "f2_score": f2,
        "roc_auc": roc,
        "pr_auc": pr,
        "false_alarm_rate": far,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "rmse": rmse,
        "mae": mae,
        "mse": mse,
        "brier_score": mse,
        "ece_10bin": ece,
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) over uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(y_prob[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_multiclass_metrics(y_true: np.ndarray, y_proba: np.ndarray, class_mapping: dict, multipliers=None) -> dict:
    """Computes full 7-class metrics, Heavy+ (C4-C6) combined capture, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    if multipliers is not None:
        m_arr = np.asarray(multipliers, dtype=float)
        y_pred = np.argmax(y_proba * m_arr, axis=1)
    else:
        y_pred = np.argmax(y_proba, axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(7))).tolist()
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    heavy_true = y_true >= 4
    heavy_pred = y_pred >= 4
    heavy_rec = float(recall_score(heavy_true, heavy_pred, zero_division=0))
    heavy_prec = float(precision_score(heavy_true, heavy_pred, zero_division=0))

    p_heavy = np.sum(y_proba[:, 4:], axis=1)
    heavy_roc = float(roc_auc_score(heavy_true.astype(int), p_heavy))
    heavy_pr = float(average_precision_score(heavy_true.astype(int), p_heavy))

    per_class = {}
    for cid in range(7):
        yb = (y_true == cid).astype(int)
        yp = (y_pred == cid).astype(int)
        pc = y_proba[:, cid]
        per_class[str(cid)] = {
            "name": class_mapping[str(cid)]["name"],
            "range": class_mapping[str(cid)]["range"],
            "support": int(np.sum(yb)),
            "precision": float(precision_score(yb, yp, zero_division=0)),
            "recall": float(recall_score(yb, yp, zero_division=0)),
            "f1_score": float(f1_score(yb, yp, zero_division=0)),
            "ovr_roc_auc": float(roc_auc_score(yb, pc)) if (yb.sum() > 0 and (1 - yb).sum() > 0) else None,
            "ovr_pr_auc": float(average_precision_score(yb, pc)) if yb.sum() > 0 else None,
        }

    return {
        "overall": {
            "accuracy": acc,
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "heavy_rain_projected_roc_auc": heavy_roc,
            "heavy_rain_projected_pr_auc": heavy_pr,
            "heavy_rain_combined_recall": heavy_rec,
            "heavy_rain_combined_precision": heavy_prec,
            "heavy_rain_support": int(np.sum(heavy_true)),
            "trace": int(sum(cm[i][i] for i in range(7))),
            "total": int(len(y_true)),
        },
        "per_class_metrics": per_class,
        "confusion_matrix": cm,
    }


def compute_bootstrap_intervals_vectorized(
    p_hat: np.ndarray,
    boot_preds: np.ndarray,
    group_means: np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict:
    """
    Computes vectorized epistemic uncertainty intervals across N test points from B bootstrap estimators:
    - Normal approximation: [p_hat - 1.96*sigma, p_hat + 1.96*sigma] clipped to [0, 1]
    - Empirical Percentile interval: [q_{alpha/2}, q_{1 - alpha/2}]
    - BCa (Bias-Corrected and Accelerated) interval using bootstrap bias-correction z0
      and grouped-jackknife / finite-sample skewness acceleration a.
    boot_preds shape: (B, N)
    group_means shape (optional, G x N): jackknife group estimates for acceleration calculation.
    """
    p_hat = np.asarray(p_hat, dtype=float)
    boot_preds = np.asarray(boot_preds, dtype=float)
    B, N = boot_preds.shape

    sigma = np.std(boot_preds, axis=0, ddof=1 if B > 1 else 0)
    z_crit = norm.ppf(1.0 - alpha / 2.0)

    # 1. Normal approximation interval
    norm_low = np.clip(p_hat - z_crit * sigma, 0.0, 1.0)
    norm_high = np.clip(p_hat + z_crit * sigma, 0.0, 1.0)

    # 2. Empirical Percentile interval
    pct_low = np.quantile(boot_preds, alpha / 2.0, axis=0)
    pct_high = np.quantile(boot_preds, 1.0 - alpha / 2.0, axis=0)

    # 3. BCa Interval (Efron 1987): tie-adjusted bias-correction z0 + training-jackknife acceleration a
    n_eq = np.sum(boot_preds == p_hat[None, :], axis=0)
    prop_lt = (np.sum(boot_preds < p_hat[None, :], axis=0) + 0.5 * n_eq) / max(1, B)
    eps = 1.0 / (2.0 * max(1, B))
    prop_lt = np.clip(prop_lt, eps, 1.0 - eps)
    z0 = norm.ppf(prop_lt)

    if group_means is not None and group_means.shape[0] >= 3:
        g_bar = np.mean(group_means, axis=0, keepdims=True)
        diff = g_bar - group_means  # (G, N) leave-one-training-fold-out influence
        ssq = np.sum(diff ** 2, axis=0)
        accel = np.where(
            ssq > 1e-18,
            np.sum(diff ** 3, axis=0) / (6.0 * (np.where(ssq > 1e-18, ssq, 1.0) ** 1.5)),
            0.0,
        )
        accel = np.clip(accel, -0.25, 0.25)
    else:
        accel = np.zeros(N, dtype=float)

    z_a1 = norm.ppf(alpha / 2.0)
    z_a2 = norm.ppf(1.0 - alpha / 2.0)

    denom1 = np.where(np.abs(1.0 - accel * (z0 + z_a1)) > 1e-6, 1.0 - accel * (z0 + z_a1), 1e-6)
    denom2 = np.where(np.abs(1.0 - accel * (z0 + z_a2)) > 1e-6, 1.0 - accel * (z0 + z_a2), 1e-6)
    alpha1 = norm.cdf(z0 + (z0 + z_a1) / denom1)
    alpha2 = norm.cdf(z0 + (z0 + z_a2) / denom2)
    alpha1 = np.clip(alpha1, eps, 1.0 - eps)
    alpha2 = np.clip(alpha2, eps, 1.0 - eps)

    bca_low = np.array([np.quantile(boot_preds[:, i], alpha1[i]) for i in range(N)])
    bca_high = np.array([np.quantile(boot_preds[:, i], alpha2[i]) for i in range(N)])

    return {
        "sigma": sigma,
        "normal_low": norm_low,
        "normal_high": norm_high,
        "percentile_low": pct_low,
        "percentile_high": pct_high,
        "bca_low": bca_low,
        "bca_high": bca_high,
        "z0": z0,
        "accel": accel,
    }


def compute_single_point_ci(
    p_hat: float,
    boot_probs: list[float] | np.ndarray,
    jackknife_probs: list[float] | np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict:
    """Computes bootstrap dispersion, Normal 95% CI, Percentile 95% CI, and BCa (or BC fallback) interval."""
    bp = np.asarray(boot_probs, dtype=float)
    B = len(bp)
    sigma = float(np.std(bp, ddof=1 if B > 1 else 0))
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    norm_low = float(max(0.0, p_hat - z_crit * sigma))
    norm_high = float(min(1.0, p_hat + z_crit * sigma))
    pct_low = float(np.quantile(bp, alpha / 2.0))
    pct_high = float(np.quantile(bp, 1.0 - alpha / 2.0))

    eps = 1.0 / (2.0 * max(1, B))
    prop_lt = float(np.clip((np.sum(bp < p_hat) + 0.5 * np.sum(bp == p_hat)) / max(1, B), eps, 1.0 - eps))
    z0 = float(norm.ppf(prop_lt))

    accel = 0.0
    has_jackknife = False
    if jackknife_probs is not None:
        jp = np.asarray(jackknife_probs, dtype=float)
        if len(jp) >= 3:
            has_jackknife = True
            diff = float(np.mean(jp)) - jp
            ssq = float(np.sum(diff ** 2))
            if ssq > 1e-18:
                accel = float(np.clip(np.sum(diff ** 3) / (6.0 * (ssq ** 1.5)), -0.25, 0.25))

    z_a1 = float(norm.ppf(alpha / 2.0))
    z_a2 = float(norm.ppf(1.0 - alpha / 2.0))
    d1 = max(1e-6, 1.0 - accel * (z0 + z_a1))
    d2 = max(1e-6, 1.0 - accel * (z0 + z_a2))
    a1 = float(np.clip(norm.cdf(z0 + (z0 + z_a1) / d1), eps, 1.0 - eps))
    a2 = float(np.clip(norm.cdf(z0 + (z0 + z_a2) / d2), eps, 1.0 - eps))
    bca_low = float(np.quantile(bp, a1))
    bca_high = float(np.quantile(bp, a2))

    return {
        "n_estimators": B,
        "sigma": sigma,
        "normal_low": norm_low,
        "normal_high": norm_high,
        "percentile_low": pct_low,
        "percentile_high": pct_high,
        "bca_low": bca_low,
        "bca_high": bca_high,
        "bc_low": bca_low,
        "bc_high": bca_high,
        "z0": z0,
        "accel": accel,
        "has_jackknife_bca": has_jackknife,
    }
