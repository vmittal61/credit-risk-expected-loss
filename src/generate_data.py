"""Synthetic Indian retail NBFC loan book & monthly delinquency panel generator.

Produces two linked tables:
  - data/loans.csv: origination-level features, 12m default flag, realized LGD & EAD
  - data/loan_monthly_status.csv: monthly DPD panel (MOB 1..N) through 2025-12

Data is fully synthetic and reproducible (SEED=42), calibrated to realistic
Indian retail secured/unsecured lending patterns (Personal, Two-Wheeler, Auto, Home).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    LOANS_CSV,
    MONTHLY_STATUS_CSV,
    N_LOANS,
    OBSERVATION_END,
    ORIGINATION_MONTHS,
    ORIGINATION_START,
    SEED,
)


PRODUCT_SPECS = {
    "Personal Loan": {
        "share": 0.34,
        "amt_mean": 3.5e5,
        "amt_std": 2.0e5,
        "amt_min": 5.0e4,
        "amt_max": 1.8e6,
        "tenure_choices": [12, 24, 36, 48, 60],
        "rate_range": (11.5, 22.0),
        "ltv_range": (0.0, 0.0),  # unsecured
        "base_logit": -1.85,
        "lgd_base": 0.72,
        "ccf_mean": 1.00,
    },
    "Two-Wheeler": {
        "share": 0.24,
        "amt_mean": 9.5e4,
        "amt_std": 3.0e4,
        "amt_min": 4.0e4,
        "amt_max": 2.2e5,
        "tenure_choices": [12, 18, 24, 36],
        "rate_range": (10.5, 19.0),
        "ltv_range": (0.65, 0.92),
        "base_logit": -2.15,
        "lgd_base": 0.48,
        "ccf_mean": 0.98,
    },
    "Auto Loan": {
        "share": 0.24,
        "amt_mean": 8.5e5,
        "amt_std": 3.5e5,
        "amt_min": 3.0e5,
        "amt_max": 2.5e6,
        "tenure_choices": [36, 48, 60, 72],
        "rate_range": (8.5, 13.0),
        "ltv_range": (0.60, 0.90),
        "base_logit": -2.65,
        "lgd_base": 0.38,
        "ccf_mean": 0.95,
    },
    "Home Loan": {
        "share": 0.18,
        "amt_mean": 3.8e6,
        "amt_std": 1.6e6,
        "amt_min": 1.2e6,
        "amt_max": 1.2e7,
        "tenure_choices": [120, 180, 240],
        "rate_range": (8.2, 10.8),
        "ltv_range": (0.50, 0.85),
        "base_logit": -3.20,
        "lgd_base": 0.22,
        "ccf_mean": 0.92,
    },
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))


def _emi(principal: float, annual_rate_pct: float, tenure_months: int) -> float:
    r = (annual_rate_pct / 100.0) / 12.0
    if r == 0:
        return principal / tenure_months
    return principal * r * ((1.0 + r) ** tenure_months) / (((1.0 + r) ** tenure_months) - 1.0)


def generate_dataset(n_loans: int = N_LOANS, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    vintage_dates = pd.date_range(ORIGINATION_START, periods=ORIGINATION_MONTHS, freq="MS")
    obs_end = pd.Timestamp(OBSERVATION_END)

    products = list(PRODUCT_SPECS.keys())
    product_shares = [PRODUCT_SPECS[p]["share"] for p in products]

    chosen_products = rng.choice(products, size=n_loans, p=product_shares)
    orig_dates = rng.choice(vintage_dates, size=n_loans)
    emp_types = rng.choice(
        ["Salaried", "Self-Employed", "Gig / Informal"],
        size=n_loans,
        p=[0.58, 0.30, 0.12],
    )
    city_tiers = rng.choice(["Tier 1", "Tier 2", "Tier 3"], size=n_loans, p=[0.42, 0.36, 0.22])

    bureau_score = np.clip(rng.normal(722, 62, size=n_loans), 520, 880).round(0).astype(int)
    age_years = np.clip(rng.normal(35, 9, size=n_loans), 21, 63).round(0).astype(int)
    foir = np.clip(rng.beta(2.6, 3.6, size=n_loans) * 0.85, 0.10, 0.82).round(3)
    prior_enq = rng.poisson(1.6, size=n_loans).clip(0, 10)
    dpd_hist = rng.choice([0, 30, 60, 90], size=n_loans, p=[0.77, 0.13, 0.06, 0.04])

    loan_amt = np.zeros(n_loans)
    tenure = np.zeros(n_loans, dtype=int)
    interest_rate = np.zeros(n_loans)
    ltv = np.zeros(n_loans)
    base_logit = np.zeros(n_loans)
    lgd_base = np.zeros(n_loans)

    for p, spec in PRODUCT_SPECS.items():
        mask = chosen_products == p
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        loan_amt[mask] = np.clip(
            rng.normal(spec["amt_mean"], spec["amt_std"], size=cnt),
            spec["amt_min"],
            spec["amt_max"],
        ).round(-3)
        tenure[mask] = rng.choice(spec["tenure_choices"], size=cnt)
        # Mild risk-based pricing: lower bureau score -> slightly higher APR
        score_adj = np.clip((750 - bureau_score[mask]) / 300.0, -0.2, 0.9)
        lo, hi = spec["rate_range"]
        interest_rate[mask] = np.clip(
            lo + (hi - lo) * (0.25 + 0.55 * score_adj + rng.normal(0, 0.12, size=cnt)),
            lo,
            hi,
        ).round(2)
        ltv_lo, ltv_hi = spec["ltv_range"]
        if ltv_hi > 0:
            ltv[mask] = rng.uniform(ltv_lo, ltv_hi, size=cnt).round(3)
        base_logit[mask] = spec["base_logit"]
        lgd_base[mask] = spec["lgd_base"]

    # Slight macro tightening / seasoning drift in H2 2024 OOT vintages
    vintage_month_idx = np.array(
        [(pd.Timestamp(d).year - 2023) * 12 + pd.Timestamp(d).month - 1 for d in orig_dates]
    )
    macro_effect = np.where(vintage_month_idx >= 18, 0.16, 0.0) + 0.015 * np.sin(
        vintage_month_idx * 2 * np.pi / 12
    )

    emp_effect = np.where(
        emp_types == "Salaried", -0.20, np.where(emp_types == "Self-Employed", 0.22, 0.62)
    )
    tier_effect = np.where(city_tiers == "Tier 1", -0.10, np.where(city_tiers == "Tier 2", 0.06, 0.24))

    # Ground-truth latent logit for 12-month default (90+ DPD)
    logit_pd = (
        base_logit
        - 0.0155 * (bureau_score - 700)
        + 2.65 * (foir - 0.35)
        + 1.35 * np.maximum(ltv - 0.60, 0.0)
        + 0.23 * prior_enq
        + 0.014 * dpd_hist
        + emp_effect
        + tier_effect
        - 0.010 * (age_years - 35)
        + macro_effect
        + rng.normal(0.0, 0.25, size=n_loans)
    )
    true_pd_12m = _sigmoid(logit_pd)
    default_12m = rng.binomial(1, true_pd_12m).astype(int)

    # Generate realistic monthly DPD panel + realized EAD/LGD for defaulters
    loans_rows = []
    panel_rows = []

    for i in range(n_loans):
        loan_id = f"LN{100001 + i}"
        orig = pd.Timestamp(orig_dates[i])
        prod = chosen_products[i]
        spec = PRODUCT_SPECS[prod]
        amt = float(loan_amt[i])
        ten = int(tenure[i])
        apr = float(interest_rate[i])
        emi = _emi(amt, apr, ten)
        monthly_r = (apr / 100.0) / 12.0

        max_mob_obs = (obs_end.year - orig.year) * 12 + (obs_end.month - orig.month)
        max_mob = min(max_mob_obs, ten)

        # Pick default month within MOB 3..12 if default_12m == 1
        default_mob = int(rng.integers(3, 13)) if default_12m[i] == 1 else None
        # Allow a few post-12m late defaults for realistic vintage curve rise after MOB 12
        late_default_mob = None
        if default_12m[i] == 0 and max_mob > 12:
            late_prob = float(np.clip(true_pd_12m[i] * 0.45, 0.005, 0.18))
            if rng.random() < late_prob:
                late_default_mob = int(rng.integers(13, max_mob + 1))

        event_mob = default_mob if default_mob is not None else late_default_mob

        # Temporary non-default slip probability (creates realistic 30/60 DPD cure paths)
        slip_prob = float(np.clip(0.015 + 0.14 * true_pd_12m[i], 0.01, 0.12))

        balance = amt
        current_dpd = 0
        ead_at_default = 0.0
        recovery_amount = 0.0
        realized_lgd = 0.0
        ever_30_12m = 0
        ever_60_12m = 0
        ever_90_ever = 0

        for mob in range(1, max_mob + 1):
            report_month = (orig + pd.DateOffset(months=mob)).strftime("%Y-%m")
            if balance <= 0:
                status = "CLOSED"
                dpd = 0
            elif event_mob is not None and mob >= event_mob:
                dpd = 90
                status = "90+ DPD"
                ever_90_ever = 1
                if mob == event_mob:
                    # EAD reflects amortizing balance plus slight accrued interest/fees
                    ccf = float(np.clip(rng.normal(spec["ccf_mean"], 0.03), 0.85, 1.08))
                    ead_at_default = round(balance * ccf, 2)
                    # LGD increases with LTV (for secured loans) and macro stress
                    ltv_adj = 0.25 * max(float(ltv[i]) - 0.65, 0.0) if ltv[i] > 0 else 0.0
                    raw_lgd = lgd_base[i] + ltv_adj + rng.normal(0.0, 0.09)
                    realized_lgd = float(np.clip(raw_lgd, 0.05, 0.96))
                    recovery_amount = round(ead_at_default * (1.0 - realized_lgd), 2)
                # Write off partial balance post-default after recovery lag
                balance = max(0.0, balance - (emi * 0.10))
            elif event_mob is not None and mob == event_mob - 1:
                dpd = 60
                status = "60 DPD"
            elif event_mob is not None and mob == event_mob - 2:
                dpd = 30
                status = "30 DPD"
            else:
                if current_dpd == 0:
                    if rng.random() < slip_prob:
                        dpd = 30
                        status = "30 DPD"
                    else:
                        dpd = 0
                        status = "CURRENT"
                elif current_dpd == 30:
                    u = rng.random()
                    if u < 0.62:
                        dpd = 0
                        status = "CURRENT"
                    elif u < 0.88:
                        dpd = 30
                        status = "30 DPD"
                    else:
                        dpd = 60
                        status = "60 DPD"
                else:  # 60 DPD temporary slip cures back to 30 or Current
                    u = rng.random()
                    if u < 0.55:
                        dpd = 0
                        status = "CURRENT"
                    else:
                        dpd = 30
                        status = "30 DPD"

                # Amortize principal on performing or cured payments
                if status != "90+ DPD":
                    interest_due = balance * monthly_r
                    principal_paid = max(0.0, emi - interest_due)
                    balance = max(0.0, balance - principal_paid)

            current_dpd = dpd
            if mob <= 12:
                if dpd >= 30:
                    ever_30_12m = 1
                if dpd >= 60:
                    ever_60_12m = 1

            panel_rows.append(
                {
                    "loan_id": loan_id,
                    "vintage_month": orig.strftime("%Y-%m"),
                    "report_month": report_month,
                    "mob": mob,
                    "product": prod,
                    "dpd_bucket": dpd,
                    "status": status,
                    "outstanding_balance_inr": round(balance, 2),
                }
            )

        # Latest balance snapshot at MOB 12 or current
        # Keep origination EAD proxy for non-defaulted loans
        ead_proxy = round(float(amt) * float(np.clip(spec["ccf_mean"] - 0.14, 0.68, 0.96)), 2)

        loans_rows.append(
            {
                "loan_id": loan_id,
                "origination_date": orig.strftime("%Y-%m-%d"),
                "vintage_month": orig.strftime("%Y-%m"),
                "product": prod,
                "employment_type": emp_types[i],
                "city_tier": city_tiers[i],
                "bureau_score": int(bureau_score[i]),
                "age_years": int(age_years[i]),
                "foir": float(foir[i]),
                "ltv": float(ltv[i]),
                "tenure_months": ten,
                "interest_rate_pct": apr,
                "loan_amount_inr": round(amt, 2),
                "prior_enquiries_6m": int(prior_enq[i]),
                "dpd_history_max_12m": int(dpd_hist[i]),
                "default_12m": int(default_12m[i]),
                "ever_30dpd_12m": ever_30_12m,
                "ever_60dpd_12m": ever_60_12m,
                "ever_90dpd": ever_90_ever,
                "default_mob": default_mob if default_mob is not None else np.nan,
                "ead_inr": round(ead_at_default, 2) if default_12m[i] == 1 else ead_proxy,
                "realized_lgd": round(realized_lgd, 4) if default_12m[i] == 1 else np.nan,
                "recovery_amount_inr": round(recovery_amount, 2) if default_12m[i] == 1 else np.nan,
                "is_oot": int(orig.strftime("%Y-%m") >= "2024-07"),
            }
        )

    loans_df = pd.DataFrame(loans_rows)
    panel_df = pd.DataFrame(panel_rows)
    return loans_df, panel_df


def save_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    loans_df, panel_df = generate_dataset()
    loans_df.to_csv(LOANS_CSV, index=False)
    panel_df.to_csv(MONTHLY_STATUS_CSV, index=False)
    return loans_df, panel_df


if __name__ == "__main__":
    loans_df, panel_df = save_dataset()
    print(f"Saved {len(loans_df):,} loans -> {LOANS_CSV}")
    print(f"Saved {len(panel_df):,} monthly panel rows -> {MONTHLY_STATUS_CSV}")
    print(f"Overall 12m default rate: {loans_df['default_12m'].mean():.2%}")
