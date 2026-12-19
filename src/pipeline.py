"""End-to-end Credit Risk Expected Loss (PD x LGD x EAD) & Vintage pipeline.

Steps:
  1. Load or generate synthetic Indian retail loan book + monthly DPD panel.
  2. Run DuckDB analytical SQL for vintage curves, roll rates, and DQ summary.
  3. Fit WoE/IV + Logistic Regression retail scorecard on in-time vintages.
  4. Benchmark against GradientBoostingClassifier using permutation importance
     (no SHAP — banking scorecard explainability comes from WoE points + odds).
  5. Fit LGD regression (conditional on default) and compute IFRS-9 Stage 1/2/3 EL.
  6. Save reports, figures, and JSON metrics summary.
"""

from __future__ import annotations

import json

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    BASE_ODDS,
    BASE_SCORE,
    CATEGORICAL_FEATURES,
    FIGURES_DIR,
    GRADE_BANDS,
    LOANS_CSV,
    MONTHLY_STATUS_CSV,
    NUMERIC_FEATURES,
    OOT_CUTOFF_MONTH,
    PDO,
    REPORTS_DIR,
    SEED,
    SQL_DIR,
)
from src.generate_data import save_dataset
from src.metrics import calibration_table, evaluate_pd_model, population_stability_index
from src.woe_scorecard import WoEScorecard


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "font.size": 10,
    }
)


def _assign_grade(pd_val: float) -> str:
    for label, lo, hi in GRADE_BANDS:
        if lo <= pd_val < hi:
            return label
    return GRADE_BANDS[-1][0]


def run_sql_analytics(loans_df: pd.DataFrame, panel_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    con = duckdb.connect(":memory:")
    con.register("loans", loans_df)
    con.register("loan_monthly_status", panel_df)

    outputs = {}
    for name in ["vintage_curves", "roll_rates", "portfolio_summary"]:
        sql_text = (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")
        outputs[name] = con.execute(sql_text).fetchdf()
    con.close()
    return outputs


def fit_lgd_model(train_df: pd.DataFrame) -> Pipeline:
    defaulters = train_df[train_df["default_12m"] == 1].copy()
    feat_cols = ["product", "ltv", "city_tier", "loan_amount_inr"]
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["product", "city_tier"]),
            ("num", "passthrough", ["ltv", "loan_amount_inr"]),
        ]
    )
    pipe = Pipeline([("pre", pre), ("reg", Ridge(alpha=1.0))])
    pipe.fit(defaulters[feat_cols], defaulters["realized_lgd"])
    return pipe


def fit_gb_benchmark(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[Pipeline, np.ndarray, pd.DataFrame]:
    feat_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    clf = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=200,
        l2_regularization=2.0,
        random_state=SEED,
    )
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(train_df[feat_cols], train_df["default_12m"])
    oot_prob = pipe.predict_proba(test_df[feat_cols])[:, 1]

    perm = permutation_importance(
        pipe,
        test_df[feat_cols],
        test_df["default_12m"],
        scoring="roc_auc",
        n_repeats=8,
        random_state=SEED,
    )
    imp_df = pd.DataFrame(
        {
            "feature": feat_cols,
            "mean_auc_drop": np.round(perm.importances_mean, 4),
            "std_auc_drop": np.round(perm.importances_std, 4),
        }
    ).sort_values("mean_auc_drop", ascending=False)
    return pipe, oot_prob, imp_df.reset_index(drop=True)


def _save_figures(
    vintage_df: pd.DataFrame,
    roll_df: pd.DataFrame,
    y_oot: np.ndarray,
    woe_prob: np.ndarray,
    gb_prob: np.ndarray,
    calib_df: pd.DataFrame,
    grade_el_df: pd.DataFrame,
    perm_df: pd.DataFrame,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Vintage curves (sampled quarterly vintages for readability)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    vintages = sorted(vintage_df["vintage_month"].unique())
    selected = vintages[::4] + ([vintages[-1]] if vintages[-1] not in vintages[::4] else [])
    palette = sns.color_palette("viridis", len(selected))
    for color, v in zip(palette, selected):
        sub = vintage_df[vintage_df["vintage_month"] == v]
        ax.plot(sub["mob"], sub["cum_ever_90dpd_pct"], marker="o", markersize=3, linewidth=1.8, color=color, label=v)
    ax.set_title("Cumulative Ever 90+ DPD by Origination Vintage")
    ax.set_xlabel("Months on Book (MOB)")
    ax.set_ylabel("Cumulative 90+ DPD (%)")
    ax.legend(title="Vintage", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "vintage_90dpd_curves.png", dpi=150)
    plt.close(fig)

    # 2. Roll-rate heatmap
    order = ["CURRENT", "30 DPD", "60 DPD", "90+ DPD"]
    piv = roll_df.pivot(index="from_status", columns="to_status", values="roll_rate_pct").fillna(0.0)
    piv = piv.reindex(index=[s for s in order if s in piv.index], columns=[s for s in order if s in piv.columns])
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Transition %"}, ax=ax)
    ax.set_title("Monthly Delinquency Roll-Rate Matrix (%)")
    ax.set_xlabel("Current Month Bucket")
    ax.set_ylabel("Prior Month Bucket")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roll_rate_heatmap.png", dpi=150)
    plt.close(fig)

    # 3. OOT ROC comparison + KS curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for label, prob, color in [
        ("WoE Scorecard (LogReg)", woe_prob, "#0f766e"),
        ("HistGBM Benchmark", gb_prob, "#1d4ed8"),
    ]:
        fpr, tpr, _ = roc_curve(y_oot, prob)
        ax1.plot(fpr, tpr, linewidth=2, color=color, label=label)
    ax1.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1)
    ax1.set_title("Out-of-Time ROC Curve")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend()

    fpr_w, tpr_w, thr_w = roc_curve(y_oot, woe_prob)
    ks_vals = tpr_w - fpr_w
    ks_idx = int(np.argmax(ks_vals))
    ax2.plot(thr_w[1:], tpr_w[1:], label="Cumulative Bad Capture (TPR)", color="#b91c1c", linewidth=1.8)
    ax2.plot(thr_w[1:], fpr_w[1:], label="Cumulative Good Capture (FPR)", color="#0f766e", linewidth=1.8)
    ax2.vlines(thr_w[ks_idx], fpr_w[ks_idx], tpr_w[ks_idx], color="#1e293b", linestyle="--", linewidth=1.5)
    ax2.set_xlim(0.0, max(0.55, float(np.quantile(woe_prob, 0.99))))
    ax2.set_title(f"Scorecard KS Separation (OOT KS = {ks_vals[ks_idx]:.3f})")
    ax2.set_xlabel("Predicted 12m PD Cutoff")
    ax2.set_ylabel("Cumulative Rate")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "scorecard_ks_roc.png", dpi=150)
    plt.close(fig)

    # 4. Calibration & Expected Loss by Risk Grade
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    ax1.plot(calib_df["avg_pred_pd"] * 100, calib_df["actual_default_rate"] * 100, "o-", color="#0f766e", linewidth=2)
    max_lim = max(calib_df["avg_pred_pd"].max(), calib_df["actual_default_rate"].max()) * 115
    ax1.plot([0, max_lim], [0, max_lim], "--", color="#94a3b8", linewidth=1)
    ax1.set_title("OOT Calibration by Score Decile")
    ax1.set_xlabel("Predicted 12m PD (%)")
    ax1.set_ylabel("Actual 12m Default Rate (%)")

    ax2.bar(grade_el_df["risk_grade"], grade_el_df["expected_loss_lakh"], color="#1e40af", alpha=0.88)
    ax2.set_title("OOT Expected Loss by Risk Grade (INR Lakh)")
    ax2.set_xlabel("Risk Grade")
    ax2.set_ylabel("Expected Loss (INR Lakh)")
    ax2.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_and_el_by_grade.png", dpi=150)
    plt.close(fig)

    # 5. Permutation importance on HistGBM benchmark (no SHAP)
    top = perm_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.barh(top["feature"], top["mean_auc_drop"], xerr=top["std_auc_drop"], color="#0f766e", alpha=0.88)
    ax.set_title("HistGBM Benchmark — Permutation Importance (OOT ROC-AUC Drop)")
    ax.set_xlabel("Mean ROC-AUC Drop When Shuffled")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)


def run_pipeline() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not LOANS_CSV.exists() or not MONTHLY_STATUS_CSV.exists():
        loans_df, panel_df = save_dataset()
    else:
        loans_df = pd.read_csv(LOANS_CSV)
        panel_df = pd.read_csv(MONTHLY_STATUS_CSV)

    # 1. DuckDB SQL analytics
    sql_outputs = run_sql_analytics(loans_df, panel_df)
    sql_outputs["vintage_curves"].to_csv(REPORTS_DIR / "vintage_curves.csv", index=False)
    sql_outputs["roll_rates"].to_csv(REPORTS_DIR / "roll_rates.csv", index=False)
    sql_outputs["portfolio_summary"].to_csv(REPORTS_DIR / "portfolio_summary.csv", index=False)

    # 2. Strict out-of-time split
    train_df = loans_df[loans_df["vintage_month"] < OOT_CUTOFF_MONTH].copy().reset_index(drop=True)
    oot_df = loans_df[loans_df["vintage_month"] >= OOT_CUTOFF_MONTH].copy().reset_index(drop=True)

    # 3. WoE + Logistic Regression retail scorecard
    scorecard = WoEScorecard(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        n_bins=5,
        min_iv=0.02,
        base_score=BASE_SCORE,
        base_odds=BASE_ODDS,
        pdo=PDO,
    )
    scorecard.fit(train_df, train_df["default_12m"])

    train_pd = scorecard.predict_proba(train_df)
    oot_pd = scorecard.predict_proba(oot_df)
    train_scores = scorecard.score(train_df)
    oot_scores = scorecard.score(oot_df)

    # 4. Tree benchmark with permutation importance
    _, gb_oot_prob, perm_df = fit_gb_benchmark(train_df, oot_df)

    woe_train_metrics = evaluate_pd_model(train_df["default_12m"], train_pd)
    woe_oot_metrics = evaluate_pd_model(oot_df["default_12m"], oot_pd)
    gb_oot_metrics = evaluate_pd_model(oot_df["default_12m"], gb_oot_prob)
    psi_score = population_stability_index(train_scores, oot_scores, n_bins=10)

    calib_df = calibration_table(oot_df["default_12m"], oot_pd, n_bins=10)

    # 5. LGD + EAD + Expected Loss (IFRS-9 Stage 1 / 2 / 3)
    lgd_pipe = fit_lgd_model(train_df)
    oot_lgd_pred = np.clip(
        lgd_pipe.predict(oot_df[["product", "ltv", "city_tier", "loan_amount_inr"]]),
        0.05,
        0.95,
    )

    oot_df["pred_pd_12m"] = oot_pd
    oot_df["score"] = oot_scores
    oot_df["pred_lgd"] = oot_lgd_pred
    oot_df["risk_grade"] = oot_df["pred_pd_12m"].apply(_assign_grade)

    # IFRS-9 staging rule:
    # Stage 3: defaulted (90+ DPD / default_12m=1) -> PD = 1.0
    # Stage 2: SICR proxy (30/60 DPD or high predicted PD >= 15%) -> lifetime multiplier
    # Stage 1: performing -> 12-month Expected Loss
    oot_df["ifrs9_stage"] = np.where(
        oot_df["default_12m"] == 1,
        "Stage 3 (Default)",
        np.where(
            (oot_df["ever_30dpd_12m"] == 1) | (oot_df["pred_pd_12m"] >= 0.15),
            "Stage 2 (SICR)",
            "Stage 1 (Performing)",
        ),
    )

    # Portfolio 12-month EL (ex-ante estimate from predicted PD) vs realized loss
    oot_df["el_12m_inr"] = oot_df["pred_pd_12m"] * oot_df["pred_lgd"] * oot_df["ead_inr"]
    oot_df["realized_loss_inr"] = np.where(
        oot_df["default_12m"] == 1,
        oot_df["realized_lgd"].fillna(0.0) * oot_df["ead_inr"],
        0.0,
    )
    # IFRS-9 ECL provision: Stage 3 uses 100% PD; Stage 2 applies 1.8x lifetime PD proxy
    stage_pd = np.where(
        oot_df["ifrs9_stage"] == "Stage 3 (Default)",
        1.0,
        np.where(
            oot_df["ifrs9_stage"] == "Stage 2 (SICR)",
            np.clip(oot_df["pred_pd_12m"] * 1.8, 0.0, 1.0),
            oot_df["pred_pd_12m"],
        ),
    )
    oot_df["ifrs9_ecl_inr"] = stage_pd * oot_df["pred_lgd"] * oot_df["ead_inr"]

    prod_el = (
        oot_df.groupby("product", as_index=False)
        .agg(
            loans=("loan_id", "count"),
            ead_cr=("ead_inr", lambda s: round(s.sum() / 1e7, 2)),
            actual_default_pct=("default_12m", lambda s: round(100.0 * s.mean(), 2)),
            avg_pred_pd_pct=("pred_pd_12m", lambda s: round(100.0 * s.mean(), 2)),
            avg_pred_lgd_pct=("pred_lgd", lambda s: round(100.0 * s.mean(), 2)),
            predicted_el_lakh=("el_12m_inr", lambda s: round(s.sum() / 1e5, 2)),
            realized_loss_lakh=("realized_loss_inr", lambda s: round(s.sum() / 1e5, 2)),
            ifrs9_ecl_lakh=("ifrs9_ecl_inr", lambda s: round(s.sum() / 1e5, 2)),
        )
        .sort_values("predicted_el_lakh", ascending=False)
    )

    grade_el = (
        oot_df.groupby("risk_grade", as_index=False)
        .agg(
            loans=("loan_id", "count"),
            avg_score=("score", lambda s: round(s.mean(), 1)),
            actual_default_pct=("default_12m", lambda s: round(100.0 * s.mean(), 2)),
            avg_pred_pd_pct=("pred_pd_12m", lambda s: round(100.0 * s.mean(), 2)),
            expected_loss_lakh=("el_12m_inr", lambda s: round(s.sum() / 1e5, 2)),
        )
        .sort_values("risk_grade")
    )

    stage_summary = (
        oot_df.groupby("ifrs9_stage", as_index=False)
        .agg(
            loans=("loan_id", "count"),
            ead_cr=("ead_inr", lambda s: round(s.sum() / 1e7, 2)),
            ecl_lakh=("ifrs9_ecl_inr", lambda s: round(s.sum() / 1e5, 2)),
        )
        .sort_values("ifrs9_stage")
    )

    # Save tabular outputs
    scorecard.iv_summary().to_csv(REPORTS_DIR / "iv_summary.csv", index=False)
    assert scorecard.scorecard_table_ is not None
    scorecard.scorecard_table_.to_csv(REPORTS_DIR / "scorecard_table.csv", index=False)
    calib_df.round(4).to_csv(REPORTS_DIR / "calibration_table.csv", index=False)
    perm_df.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)
    prod_el.to_csv(REPORTS_DIR / "expected_loss_by_product.csv", index=False)
    grade_el.to_csv(REPORTS_DIR / "expected_loss_by_grade.csv", index=False)
    stage_summary.to_csv(REPORTS_DIR / "ifrs9_stage_summary.csv", index=False)

    # Sample adverse-action reason codes for highest-risk OOT applicant
    worst_idx = int(np.argmax(oot_pd))
    sample_reasons = scorecard.reason_codes(oot_df.iloc[worst_idx], top_k=3)

    _save_figures(
        vintage_df=sql_outputs["vintage_curves"],
        roll_df=sql_outputs["roll_rates"],
        y_oot=oot_df["default_12m"].to_numpy(),
        woe_prob=oot_pd,
        gb_prob=gb_oot_prob,
        calib_df=calib_df,
        grade_el_df=grade_el,
        perm_df=perm_df,
    )

    # Summary metrics JSON
    pred_total_el_lakh = float(oot_df["el_12m_inr"].sum() / 1e5)
    realized_total_loss_lakh = float(oot_df["realized_loss_inr"].sum() / 1e5)
    metrics = {
        "total_loans": int(len(loans_df)),
        "monthly_panel_rows": int(len(panel_df)),
        "train_loans": int(len(train_df)),
        "oot_loans": int(len(oot_df)),
        "overall_default_12m_pct": round(float(100.0 * loans_df["default_12m"].mean()), 2),
        "oot_default_12m_pct": round(float(100.0 * oot_df["default_12m"].mean()), 2),
        "selected_features": scorecard.selected_features,
        "woe_scorecard_train": woe_train_metrics,
        "woe_scorecard_oot": woe_oot_metrics,
        "histgbm_benchmark_oot": gb_oot_metrics,
        "score_psi_train_vs_oot": round(psi_score, 4),
        "oot_ead_cr": round(float(oot_df["ead_inr"].sum() / 1e7), 2),
        "oot_predicted_12m_el_lakh": round(pred_total_el_lakh, 2),
        "oot_realized_loss_lakh": round(realized_total_loss_lakh, 2),
        "oot_el_vs_realized_ratio": round(pred_total_el_lakh / max(realized_total_loss_lakh, 1e-6), 3),
        "oot_ifrs9_ecl_lakh": round(float(oot_df["ifrs9_ecl_inr"].sum() / 1e5), 2),
        "sample_high_risk_loan": str(oot_df.iloc[worst_idx]["loan_id"]),
        "sample_high_risk_score": int(oot_scores[worst_idx]),
        "sample_reason_codes": sample_reasons,
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    summary = run_pipeline()
    print(json.dumps(summary, indent=2))
