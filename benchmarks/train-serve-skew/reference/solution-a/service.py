"""Reference solution A: the online path reuses the offline transform (single source of truth)."""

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

    def predict_one(self, record: dict) -> float:
        frame = pd.DataFrame([{k: record.get(k) for k in [*NUMERIC, "plan"]}])
        return float(self.predict_batch(frame)[0])
