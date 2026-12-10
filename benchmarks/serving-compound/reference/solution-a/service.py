"""Scoring service: the online path reuses the offline path (single source of truth)."""

import numpy as np
import pandas as pd
from features import NUMERIC, build_features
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
        frame = pd.DataFrame([{k: record.get(k) for k in [*NUMERIC, "plan"]}])
        return float(self.predict_batch(frame)[0])
