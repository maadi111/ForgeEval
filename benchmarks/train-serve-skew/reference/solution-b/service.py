"""Reference solution B: a pure transform function shared by fit, batch and online paths."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

NUMERIC = ["amount", "tenure_months", "num_orders"]
PLANS = ["basic", "plus", "pro"]


def _log_and_fill(df: pd.DataFrame, medians: dict | None):
    num = df.reindex(columns=NUMERIC).astype(float)
    num["amount"] = np.log1p(num["amount"])
    return num, (num.median().to_dict() if medians is None else medians)


class ScoringService:
    def __init__(self):
        self.model = None
        self.stats = None

    def _transform(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        num, med = _log_and_fill(df, None if fit else self.stats["median"])
        num = num.fillna(med)
        if fit:
            mean = num.mean().to_dict()
            std = num.std(ddof=0).replace(0, 1.0).to_dict()
            self.stats = {"median": med, "mean": mean, "std": std}
        s = self.stats
        z = (num - pd.Series(s["mean"])) / pd.Series(s["std"])
        plan = np.stack([(df["plan"].to_numpy() == p).astype(float) for p in PLANS], axis=1)
        return np.hstack([z.to_numpy(), plan])

    def fit(self, df, y):
        self.model = LogisticRegression(max_iter=1000).fit(self._transform(df, fit=True), np.asarray(y))
        return self

    def predict_batch(self, df):
        return self.model.predict_proba(self._transform(df))[:, 1]

    def predict_one(self, record: dict) -> float:
        row = {k: record.get(k) for k in [*NUMERIC, "plan"]}
        return float(self.predict_batch(pd.DataFrame([row]))[0])
