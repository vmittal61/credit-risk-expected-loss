"""Weight of Evidence (WoE), Information Value (IV), and points-based retail scorecard.

Uses transparent WoE binning + L2-regularized Logistic Regression scaled via
Points to Double the Odds (PDO) so every decision comes with deterministic
adverse-action reason codes — no black-box post-hoc explainer required.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


EPS = 0.5  # Laplace-style count smoothing inside WoE bins


@dataclass
class BinTable:
    feature: str
    is_numeric: bool
    edges: np.ndarray | None
    mapping: dict[str, float]
    table: pd.DataFrame
    iv: float


class WoEScorecard:
    def __init__(
        self,
        numeric_features: list[str],
        categorical_features: list[str],
        n_bins: int = 5,
        min_iv: float = 0.02,
        base_score: float = 600.0,
        base_odds: float = 50.0,
        pdo: float = 20.0,
    ) -> None:
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.n_bins = n_bins
        self.min_iv = min_iv
        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo

        self.factor = pdo / math.log(2.0)
        self.offset = base_score - self.factor * math.log(base_odds)

        self.bin_tables: dict[str, BinTable] = {}
        self.selected_features: list[str] = []
        self.model: LogisticRegression | None = None
        self.scorecard_table_: pd.DataFrame | None = None

    @staticmethod
    def _compute_woe_table(feature: str, bins: pd.Series, y: np.ndarray) -> tuple[pd.DataFrame, float]:
        tmp = pd.DataFrame({"bin": bins.astype(str), "target": y})
        grp = tmp.groupby("bin", observed=True)["target"].agg(["count", "sum"]).reset_index()
        grp = grp.rename(columns={"sum": "bads"})
        grp["goods"] = grp["count"] - grp["bads"]

        total_bads = grp["bads"].sum()
        total_goods = grp["goods"].sum()

        # Smooth zero-event bins cleanly
        bad_dist = (grp["bads"] + EPS) / (total_bads + EPS * len(grp))
        good_dist = (grp["goods"] + EPS) / (total_goods + EPS * len(grp))

        # Positive WoE => higher bad rate (higher log-odds of default)
        grp["bad_rate"] = grp["bads"] / grp["count"]
        grp["woe"] = np.log(bad_dist / good_dist)
        grp["iv_component"] = (bad_dist - good_dist) * grp["woe"]
        grp.insert(0, "feature", feature)
        return grp, float(grp["iv_component"].sum())

    def _fit_numeric_bin(self, col: str, s: pd.Series, y: np.ndarray) -> BinTable:
        # Handle zero-inflated columns like LTV (unsecured = 0) and dpd_history_max_12m
        unique_vals = np.sort(s.dropna().unique())
        if len(unique_vals) <= self.n_bins:
            edges = np.array([-np.inf] + list((unique_vals[:-1] + unique_vals[1:]) / 2.0) + [np.inf])
        else:
            qs = np.linspace(0.0, 1.0, self.n_bins + 1)
            raw_edges = np.unique(np.quantile(s.dropna(), qs))
            if len(raw_edges) <= 2:
                edges = np.array([-np.inf, float(s.median()), np.inf])
            else:
                edges = np.concatenate(([-np.inf], raw_edges[1:-1], [np.inf]))

        binned = pd.cut(s, bins=edges, include_lowest=True).astype(str)
        tbl, iv = self._compute_woe_table(col, binned, y)
        # Keep natural interval order
        order_map = {str(b): idx for idx, b in enumerate(pd.cut(s, bins=edges, include_lowest=True).cat.categories)}
        tbl["_ord"] = tbl["bin"].map(order_map).fillna(999)
        tbl = tbl.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
        mapping = dict(zip(tbl["bin"], tbl["woe"]))
        return BinTable(feature=col, is_numeric=True, edges=edges, mapping=mapping, table=tbl, iv=iv)

    def _fit_categorical_bin(self, col: str, s: pd.Series, y: np.ndarray) -> BinTable:
        filled = s.fillna("MISSING").astype(str)
        tbl, iv = self._compute_woe_table(col, filled, y)
        tbl = tbl.sort_values("woe").reset_index(drop=True)
        mapping = dict(zip(tbl["bin"], tbl["woe"]))
        return BinTable(feature=col, is_numeric=False, edges=None, mapping=mapping, table=tbl, iv=iv)

    def _assign_bin(self, bt: BinTable, s: pd.Series) -> pd.Series:
        if bt.is_numeric:
            return pd.cut(s, bins=bt.edges, include_lowest=True).astype(str)
        return s.fillna("MISSING").astype(str)

    def transform_woe(self, df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        cols = features if features is not None else self.selected_features
        out = pd.DataFrame(index=df.index)
        for col in cols:
            bt = self.bin_tables[col]
            bins = self._assign_bin(bt, df[col])
            out[col] = bins.map(bt.mapping).fillna(0.0).astype(float)
        return out

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "WoEScorecard":
        y_arr = np.asarray(y, dtype=int)
        self.bin_tables = {}
        for col in self.numeric_features:
            self.bin_tables[col] = self._fit_numeric_bin(col, df[col], y_arr)
        for col in self.categorical_features:
            self.bin_tables[col] = self._fit_categorical_bin(col, df[col], y_arr)

        self.selected_features = [
            f for f, bt in sorted(self.bin_tables.items(), key=lambda kv: kv[1].iv, reverse=True)
            if bt.iv >= self.min_iv
        ]
        if not self.selected_features:
            raise ValueError("No features passed the minimum IV threshold.")

        X_woe = self.transform_woe(df, self.selected_features)
        self.model = LogisticRegression(C=1.0, max_iter=1000)
        self.model.fit(X_woe, y_arr)

        self.scorecard_table_ = self._build_scorecard_table()
        return self

    def _build_scorecard_table(self) -> pd.DataFrame:
        assert self.model is not None
        intercept = float(self.model.intercept_[0])
        n_feat = len(self.selected_features)
        coefs = dict(zip(self.selected_features, self.model.coef_[0]))

        # ln(good/bad) = -(intercept + sum(beta_i * woe_i))
        rows = []
        for col in self.selected_features:
            bt = self.bin_tables[col]
            beta = float(coefs[col])
            for _, row in bt.table.iterrows():
                pts = -self.factor * (beta * float(row["woe"]) + intercept / n_feat) + (self.offset / n_feat)
                rows.append(
                    {
                        "feature": col,
                        "bin": row["bin"],
                        "count": int(row["count"]),
                        "bads": int(row["bads"]),
                        "bad_rate_pct": round(100.0 * float(row["bad_rate"]), 2),
                        "woe": round(float(row["woe"]), 4),
                        "iv": round(bt.iv, 4),
                        "coef": round(beta, 4),
                        "points": round(float(pts), 1),
                    }
                )
        return pd.DataFrame(rows)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        X_woe = self.transform_woe(df)
        return self.model.predict_proba(X_woe)[:, 1]

    def score(self, df: pd.DataFrame) -> np.ndarray:
        pd_hat = np.clip(self.predict_proba(df), 1e-6, 1.0 - 1e-6)
        log_odds_good_bad = np.log((1.0 - pd_hat) / pd_hat)
        return np.round(self.offset + self.factor * log_odds_good_bad, 0)

    def iv_summary(self) -> pd.DataFrame:
        rows = []
        for col, bt in self.bin_tables.items():
            strength = (
                "Strong" if bt.iv >= 0.30 else
                "Medium" if bt.iv >= 0.10 else
                "Weak" if bt.iv >= 0.02 else
                "Unpredictive"
            )
            rows.append(
                {
                    "feature": col,
                    "iv": round(bt.iv, 4),
                    "predictive_power": strength,
                    "selected": col in self.selected_features,
                }
            )
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def reason_codes(self, row: pd.Series, top_k: int = 3) -> list[str]:
        """Return top adverse drivers (features contributing the largest positive log-odds)."""
        assert self.model is not None
        df_one = pd.DataFrame([row])
        X_woe = self.transform_woe(df_one)
        contribs = []
        for col, beta in zip(self.selected_features, self.model.coef_[0]):
            risk_impact = float(beta * X_woe.iloc[0][col])
            contribs.append((col, risk_impact))
        contribs.sort(key=lambda kv: kv[1], reverse=True)
        return [f"{col} (+{val:.2f} log-odds)" for col, val in contribs[:top_k] if val > 0]
