"""Entry point: build the feature table for a prediction made at ``as_of`` (a UTC timestamp)."""

import numpy as np
import pandas as pd
from config import LONG_WINDOW_DAYS, SHORT_WINDOW_DAYS, SOURCE_UTC_OFFSET_HOURS
from schema import FEATURE_COLUMNS, MISSING_AMOUNT


def build_features(events: pd.DataFrame, as_of) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of)
    df = events.drop_duplicates("event_id")
    shift = df["source"].map(SOURCE_UTC_OFFSET_HOURS).to_numpy(dtype=float)
    ts = pd.to_datetime(df["ts"]).to_numpy() - (shift * 3600e9).astype("timedelta64[ns]")
    age = (as_of.to_datetime64() - ts) / np.timedelta64(1, "D")  # days before as_of
    keep = age >= 0
    work = pd.DataFrame({
        "user_id": df["user_id"].to_numpy()[keep],
        "age": age[keep],
        "refund": (df["status"].to_numpy()[keep] == "refund").astype(float),
        "amount": df["amount"].to_numpy()[keep],
    })
    work["in7"] = work["age"] < SHORT_WINDOW_DAYS
    work["in30"] = work["age"] < LONG_WINDOW_DAYS
    known = work["amount"] != MISSING_AMOUNT
    work["amt30"] = np.where(work["in30"] & known, work["amount"], np.nan)
    work["ref30"] = np.where(work["in30"], work["refund"], np.nan)
    g = work.groupby("user_id")
    out = pd.DataFrame({
        "n_orders_7d": g["in7"].sum().astype(float),
        "refund_rate_30d": g["ref30"].mean().fillna(0.0),
        "avg_amount_30d": g["amt30"].mean().fillna(0.0),
        "days_since_last": g["age"].min(),
    })
    out.index.name = "user_id"
    return out[FEATURE_COLUMNS].sort_index()
