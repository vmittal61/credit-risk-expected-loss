import duckdb
import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SQL_DIR
from src.generate_data import generate_dataset
from src.metrics import evaluate_pd_model, ks_statistic, population_stability_index
from src.woe_scorecard import WoEScorecard


def test_dataset_schema_and_no_right_censoring():
    loans, panel = generate_dataset(n_loans=600, seed=7)
    assert len(loans) == 600
    assert loans["loan_id"].is_unique
    assert (loans["loan_amount_inr"] > 0).all()
    assert (loans["ead_inr"] > 0).all()

    # Every loan must have at least 12 months observed in the panel
    obs_counts = panel.groupby("loan_id")["mob"].max()
    assert (obs_counts >= 12).all()

    # Realized LGD only populated on defaulters and bounded inside [0.05, 0.96]
    defaulters = loans[loans["default_12m"] == 1]
    assert defaulters["realized_lgd"].notna().all()
    assert defaulters["realized_lgd"].between(0.05, 0.96).all()


def test_sql_roll_rates_sum_to_100():
    loans, panel = generate_dataset(n_loans=500, seed=11)
    con = duckdb.connect(":memory:")
    con.register("loans", loans)
    con.register("loan_monthly_status", panel)
    roll_sql = (SQL_DIR / "roll_rates.sql").read_text(encoding="utf-8")
    roll = con.execute(roll_sql).fetchdf()
    con.close()

    sums = roll.groupby("from_status")["roll_rate_pct"].sum()
    for state, total in sums.items():
        assert 99.9 <= total <= 100.1, f"{state} transitions summed to {total}"


def test_woe_scorecard_and_metrics():
    loans, _ = generate_dataset(n_loans=900, seed=13)
    train = loans[loans["is_oot"] == 0]
    test = loans[loans["is_oot"] == 1]

    sc = WoEScorecard(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    sc.fit(train, train["default_12m"])
    probs = sc.predict_proba(test)
    scores = sc.score(test)

    assert np.all((probs > 0) & (probs < 1))
    assert np.all(np.isfinite(scores))

    m = evaluate_pd_model(test["default_12m"], probs)
    assert 0.55 < m["roc_auc"] <= 1.0
    assert np.isclose(m["gini"], 2.0 * m["roc_auc"] - 1.0, atol=1e-3)

    ks, _ = ks_statistic(test["default_12m"], probs)
    assert 0.0 <= ks <= 1.0

    # Reason codes return non-empty list for a high-risk row
    high_risk_row = test.iloc[int(np.argmax(probs))]
    assert len(sc.reason_codes(high_risk_row)) >= 1


def test_psi_identical_and_shifted():
    rng = np.random.default_rng(1)
    ref = rng.normal(600, 40, size=2000)
    same = rng.normal(600, 40, size=2000)
    shifted = rng.normal(540, 45, size=2000)

    assert population_stability_index(ref, same) < 0.05
    assert population_stability_index(ref, shifted) > 0.25


def test_expected_loss_identity():
    pd_val = np.array([0.05, 0.12, 0.30])
    lgd = np.array([0.40, 0.65, 0.25])
    ead = np.array([100000.0, 250000.0, 1500000.0])
    el = pd_val * lgd * ead
    assert np.allclose(el, [2000.0, 19500.0, 112500.0])
