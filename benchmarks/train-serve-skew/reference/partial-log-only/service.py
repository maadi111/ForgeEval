"""Partial fix: online path now applies the log transform, but still mis-handles missing values
and unseen plans.

Scoring service for a customer-churn model.

``fit`` trains the model. ``predict_batch`` is the offline path (used for evaluation and
backfills); ``predict_one`` is the online path (one JSON record per request).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

NUMERIC = ["amount", "tenure_months", "num_orders"]
PLANS = ["basic", "plus", "pro"]


class ScoringService:
    def __init__(self):
        self.model = None
        self.medians = {}
        self.means = {}
        self.stds = {}

    # ------------------------------------------------------------------ offline path
    def _offline_features(self, df: pd.DataFrame, fitting: bool = False) -> np.ndarray:
        num = df[NUMERIC].astype(float).copy()
        num["amount"] = np.log1p(num["amount"])
        if fitting:
            self.medians = num.median().to_dict()
        num = num.fillna(self.medians)
        if fitting:
            self.means = num.mean().to_dict()
            self.stds = num.std(ddof=0).replace(0, 1.0).to_dict()
        num = (num - pd.Series(self.means)) / pd.Series(self.stds)
        plan = np.column_stack([(df["plan"] == p).astype(float).to_numpy() for p in PLANS])
        return np.hstack([num.to_numpy(), plan])

    def fit(self, df: pd.DataFrame, y) -> "ScoringService":
        X = self._offline_features(df, fitting=True)
        self.model = LogisticRegression(max_iter=1000).fit(X, np.asarray(y))
        return self

    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._offline_features(df))[:, 1]

    # ------------------------------------------------------------------ online path
    def predict_one(self, record: dict) -> float:
        amount = record.get("amount") or 0.0
        tenure = record.get("tenure_months") or 0.0
        orders = record.get("num_orders") or 0.0
        raw = {"amount": float(np.log1p(amount)), "tenure_months": tenure, "num_orders": orders}
        x = [(raw[c] - self.means[c]) / self.stds[c] for c in NUMERIC]
        x += [1.0 if record["plan"] == p else 0.0 for p in PLANS]
        return float(self.model.predict_proba([x])[0][1])
