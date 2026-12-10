"""Feature engineering as a small fitted object."""

import numpy as np
import pandas as pd

NUMERIC = ["amount", "tenure_months", "num_orders"]
PLANS = ["basic", "plus", "pro"]


class FeatureBuilder:
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        num = self._numeric(df)
        self.median = num.median()
        filled = num.fillna(self.median)
        self.mean = filled.mean()
        self.std = filled.std(ddof=0).replace(0, 1.0)
        return self

    @staticmethod
    def _numeric(df: pd.DataFrame) -> pd.DataFrame:
        num = df[NUMERIC].astype(float).copy()
        num["amount"] = np.log1p(num["amount"])
        return num

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        z = (self._numeric(df).fillna(self.median) - self.mean) / self.std
        plan = np.stack([(df["plan"].to_numpy() == p).astype(float) for p in PLANS], axis=1)
        return np.hstack([z.to_numpy(), plan])
