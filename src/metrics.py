"""Credit risk model discrimination, calibration, and stability metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Return (KS statistic in [0, 1], score cutoff threshold at max separation)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    diff = tpr - fpr
    idx = int(np.argmax(diff))
    return float(diff[idx]), float(thresholds[idx])


def gini_coefficient(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(2.0 * roc_auc_score(y_true, y_prob) - 1.0)


def evaluate_pd_model(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    auc = float(roc_auc_score(y_arr, p_arr))
    ks, ks_thresh = ks_statistic(y_arr, p_arr)
    return {
        "roc_auc": round(auc, 4),
        "gini": round(2.0 * auc - 1.0, 4),
        "ks": round(ks, 4),
        "ks_threshold": round(ks_thresh, 4),
        "pr_auc": round(float(average_precision_score(y_arr, p_arr)), 4),
        "brier": round(float(brier_score_loss(y_arr, p_arr)), 5),
        "mean_pred_pd": round(float(np.mean(p_arr)), 4),
        "actual_default_rate": round(float(np.mean(y_arr)), 4),
    }


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=int), "p": np.asarray(y_prob, dtype=float)})
    df["decile"] = pd.qcut(df["p"], q=n_bins, labels=False, duplicates="drop") + 1
    out = (
        df.groupby("decile", observed=True)
        .agg(
            loans=("y", "count"),
            actual_defaults=("y", "sum"),
            avg_pred_pd=("p", "mean"),
            actual_default_rate=("y", "mean"),
        )
        .reset_index()
    )
    out["abs_gap"] = (out["avg_pred_pd"] - out["actual_default_rate"]).abs()
    return out


def population_stability_index(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """PSI comparing reference (expected) vs. OOT (actual) score/PD distributions."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts = np.histogram(exp, bins=edges)[0].astype(float)
    act_counts = np.histogram(act, bins=edges)[0].astype(float)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1.0), eps, 1.0)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1.0), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
