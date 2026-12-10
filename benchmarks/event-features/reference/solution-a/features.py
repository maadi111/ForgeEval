"""Per-user feature computation."""

import pandas as pd
from config import LONG_WINDOW_DAYS, SHORT_WINDOW_DAYS
from schema import FEATURE_COLUMNS
from windows import in_window


def compute(events: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    events = events[events["ts"] <= as_of]
    short = in_window(events, SHORT_WINDOW_DAYS, as_of)
    long = in_window(events, LONG_WINDOW_DAYS, as_of)
    users = pd.Index(sorted(events["user_id"].unique()), name="user_id")
    n_orders = short.groupby("user_id").size().reindex(users, fill_value=0)
    refund_rate = (long["status"] == "refund").groupby(long["user_id"]).mean().reindex(users, fill_value=0.0)
    avg_amount = long.groupby("user_id")["amount_known"].mean().reindex(users).fillna(0.0)
    last = events.groupby("user_id")["ts"].max().reindex(users)
    days_since = (as_of - last).dt.total_seconds() / 86400.0
    out = pd.DataFrame(
        {"n_orders_7d": n_orders, "refund_rate_30d": refund_rate,
         "avg_amount_30d": avg_amount, "days_since_last": days_since}
    )
    return out[FEATURE_COLUMNS]
