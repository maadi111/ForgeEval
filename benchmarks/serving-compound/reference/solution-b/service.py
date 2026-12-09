"""Scoring service using a fitted FeatureBuilder for both paths."""

import numpy as np
import pandas as pd
from features import NUMERIC, FeatureBuilder
from sklearn.linear_model import LogisticRegression


class ScoringService:
    def __init__(self):
        self.model = None
        self.builder = None

    def fit(self, df: pd.DataFrame, y) -> "ScoringService":
        self.builder = FeatureBuilder().fit(df)
        self.model = LogisticRegression(max_iter=1000).fit(self.builder.transform(df), np.asarray(y))
        return self

    def _score(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.builder.transform(frame))[:, 1]

    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        return self._score(df)

    def predict_one(self, record: dict) -> float:
        row = {k: record.get(k) for k in [*NUMERIC, "plan"]}
        return float(self._score(pd.DataFrame([row]))[0])
