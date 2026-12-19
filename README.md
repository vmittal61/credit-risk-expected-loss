# Retail Credit Risk — Expected Loss (PD × LGD × EAD) & Vintage Roll-Rate Engine

An end-to-end retail credit risk modeling and portfolio analytics project mirroring how bank and NBFC risk desks estimate **Expected Loss (`EL = PD × LGD × EAD`)**, track **delinquency vintage curves & roll rates in SQL**, and stage **IFRS-9 Expected Credit Loss (ECL)** provisions.

> **Data note:** The loan book (`6,000` loans, `128,411` monthly status rows) is **synthetically generated** (`src/generate_data.py`, `SEED = 42`) to mirror an Indian retail secured/unsecured NBFC portfolio (Personal Loan, Two-Wheeler, Auto Loan, Home Loan) with INR exposures, bureau scores, FOIR, LTV, and a mild macro deterioration in H2 2024 vintages. No external logins or private data are required.

## Highlights

- **No right-censoring bias:** Origination vintages `2023-01` through `2024-12` are observed through `2025-12`, ensuring every loan has at least 12 full months on book (MOB).
- **Strict out-of-time (OOT) validation:** Models are trained on `2023-01..2024-06` (`4,536` loans) and evaluated on `2024-07..2024-12` (`1,464` loans).
- **Analytical SQL in DuckDB:** Cumulative 30+/60+/90+ DPD vintage curves (`sql/vintage_curves.sql`), month-over-month roll-rate transition matrix (`sql/roll_rates.sql`), and data-quality summary checks (`sql/portfolio_summary.sql`).
- **Transparent scorecard explainability (no SHAP needed):** Features are binned via **Weight of Evidence (WoE)** and filtered by **Information Value (IV >= 0.02)** into an L2-regularized Logistic Regression scorecard scaled with `Base = 600`, `Odds = 50:1`, `PDO = 20`. Every applicant gets deterministic adverse-action reason codes directly from log-odds contributions, and the `HistGradientBoostingClassifier` benchmark is explained via **permutation importance**.
- **Full Expected Loss & IFRS-9 staging:** Conditional Ridge LGD model (product, LTV, city tier, ticket size), EAD accounting, and Stage 1 / Stage 2 (SICR proxy) / Stage 3 ECL roll-up.

## Key Results (OOT: `2024-07` to `2024-12`)

### PD Model Performance

| Model | Dataset | ROC-AUC | Gini | KS | PR-AUC | Brier | Mean Pred PD | Actual Default % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| WoE Scorecard (LogReg) | Train | 0.7825 | 0.5650 | 0.4453 | 0.4382 | 0.11957 | 17.30% | 17.31% |
| WoE Scorecard (LogReg) | **OOT** | **0.7551** | **0.5102** | **0.3984** | **0.4755** | **0.14243** | 17.35% | 21.24% |
| HistGBM Benchmark | **OOT** | 0.7529 | 0.5058 | 0.3925 | 0.4786 | 0.14273 | 17.25% | 21.24% |

- **Score PSI (Train vs. OOT):** `0.012` (population mix remained stable; the under-prediction gap from `17.35%` to `21.24%` reflects the H2 2024 macro default-rate shift—the exact scenario where risk teams apply a calibration/macro overlay).
- **Feature Selection (IV):** `bureau_score` (`0.5432`, Strong) led all predictors, followed by `product` (`0.1515`), `loan_amount_inr` (`0.1331`), `tenure_months` (`0.1234`), and `foir` (`0.1163`). `city_tier` (`0.0085`, Unpredictive) was dropped automatically.
- **Example adverse-action reason codes (`LN104984`, Score `451`):** `bureau_score (+1.07 log-odds)`, `prior_enquiries_6m (+0.63 log-odds)`, `dpd_history_max_12m (+0.38 log-odds)`.

### OOT Risk Grade Monotonicity

| Risk Grade | Loans | Avg Score | Avg Pred PD | Actual 12m Default | 12m EL (INR Lakh) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| G1 (Prime) | 152 | 603.2 | 1.90% | 5.92% | 12.38 |
| G2 (Low) | 320 | 573.4 | 4.92% | 7.19% | 50.45 |
| G3 (Moderate) | 337 | 551.0 | 10.03% | 14.54% | 82.22 |
| G4 (Elevated) | 295 | 529.4 | 18.99% | 23.39% | 129.96 |
| G5 (High) | 360 | 498.9 | 40.41% | 44.72% | 262.78 |

### Expected Loss & IFRS-9 ECL by Product (OOT)

| Product | Loans | EAD (INR Cr) | Actual Def % | Pred PD % | Pred LGD % | 12m EL (Lakh) | Realized Loss (Lakh) | IFRS-9 ECL (Lakh) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Personal Loan | 532 | 15.62 | 24.81% | 20.95% | 71.73% | 241.37 | 287.15 | 529.02 |
| Auto Loan | 354 | 26.17 | 18.93% | 13.88% | 40.26% | 140.59 | 199.99 | 354.13 |
| Home Loan | 245 | 73.51 | 9.39% | 7.58% | 22.76% | 126.03 | 188.17 | 318.37 |
| Two-Wheeler | 333 | 2.58 | 26.73% | 22.46% | 51.40% | 29.80 | 33.50 | 63.26 |
| **Total OOT** | **1,464** | **117.88** | **21.24%** | **17.35%** | — | **537.79** | **708.80** | **1,264.78** |

### Monthly Delinquency Roll Rates (SQL Output)

| From \ To | CURRENT | 30 DPD | 60 DPD | 90+ DPD |
| :--- | :---: | :---: | :---: | :---: |
| **CURRENT** | 95.32% | 4.68% | — | — |
| **30 DPD** | 47.53% | 22.07% | 30.41% | — |
| **60 DPD** | 15.58% | 11.98% | — | 72.44% |
| **90+ DPD** | — | — | — | 100.00% |

## Visual Outputs

![Cumulative 90+ DPD Vintage Curves](reports/figures/vintage_90dpd_curves.png)
![Monthly Delinquency Roll-Rate Matrix](reports/figures/roll_rate_heatmap.png)
![OOT ROC and KS Separation](reports/figures/scorecard_ks_roc.png)
![Calibration and Expected Loss by Grade](reports/figures/calibration_and_el_by_grade.png)
![HistGBM Permutation Importance](reports/figures/permutation_importance.png)

## Repository Structure

```text
credit-risk-expected-loss/
├── .github/workflows/ci.yml
├── requirements.txt
├── sql/
│   ├── vintage_curves.sql       # Cumulative 30+/60+/90+ DPD curves by MOB
│   ├── roll_rates.sql           # Month-over-month delinquency transition matrix
│   └── portfolio_summary.sql    # Product KPIs and data-quality assertions
├── src/
│   ├── config.py                # Paths, OOT cutoff, PDO scaling, grade bands
│   ├── generate_data.py         # Reproducible NBFC loan & monthly panel generator
│   ├── woe_scorecard.py         # WoE/IV binner, LogReg scorecard & reason codes
│   ├── metrics.py               # ROC-AUC, Gini, KS, PR-AUC, Brier, calibration, PSI
│   └── pipeline.py              # End-to-end orchestration, LGD/EL, charts
├── tests/
│   └── test_credit_risk.py      # Unit tests for data, SQL invariants, WoE, PSI, EL
└── reports/
    ├── figures/                 # Generated plots embedded above
    └── *.csv / metrics.json     # Scorecard, IV, vintage, roll-rate & EL outputs
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.pipeline
pytest -v
```
