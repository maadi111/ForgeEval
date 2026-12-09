"""Feature engineering used by the scoring service."""

import numpy as np
import pandas as pd

NUMERIC = ["amount", "tenure_months", "num_orders"]
PLANS = ["basic", "plus", "pro"]


def fit_stats(num: pd.DataFrame) -> dict:
    """Column statistics of a (log-transformed) numeric frame."""
    return {
        "median": num.median().to_dict(),
        "mean": num.fillna(num.median()).mean().to_dict(),
        "std": num.fillna(num.median()).std(ddof=0).replace(0, 1.0).to_dict(),
    }


def build_features(df: pd.DataFrame, stats: dict | None = None):
    """Return (feature matrix, stats). If ``stats`` is None the statistics are fitted on ``df``."""
    num = df[NUMERIC].astype(float).copy()
    num["amount"] = np.log1p(num["amount"])
    if stats is None:
        stats = fit_stats(num)
    num = num.fillna(stats["median"])
    num = (num - pd.Series(stats["mean"])) / pd.Series(stats["std"])
    plan = np.column_stack([(df["plan"] == p).astype(float).to_numpy() for p in PLANS])
    return np.hstack([num.to_numpy(), plan]), stats
