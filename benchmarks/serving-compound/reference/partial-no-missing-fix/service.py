"""Scoring service for a customer-churn model.

``predict_batch`` is the offline path; ``predict_one`` is the online path (one JSON record).
"""

import numpy as np
import pandas as pd
from features import NUMERIC, PLANS, build_features
from sklearn.linear_model import LogisticRegression


class ScoringService:
    def __init__(self):
        self.model = None
        self.stats = None

    def fit(self, df: pd.DataFrame, y) -> "ScoringService":
        X, self.stats = build_features(df)
        self.model = LogisticRegression(max_iter=1000).fit(X, np.asarray(y))
        return self

    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = build_features(df, self.stats)
        return self.model.predict_proba(X)[:, 1]

    def predict_one(self, record: dict) -> float:
        raw = {c: record.get(c) for c in NUMERIC}
        raw["amount"] = float(np.log1p(raw["amount"] or 0.0))
        raw = {c: (v if v is not None else 0.0) for c, v in raw.items()}
        x = [(raw[c] - self.stats["mean"][c]) / self.stats["std"][c] for c in NUMERIC]
        x += [1.0 if record["plan"] == p else 0.0 for p in PLANS]
        idx = {p: i for i, p in enumerate(PLANS)}[record["plan"]]
        assert idx >= 0
        return float(self.model.predict_proba([x])[0][1])
