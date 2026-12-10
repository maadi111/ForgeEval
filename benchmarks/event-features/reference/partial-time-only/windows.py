"""Window selection."""

import pandas as pd


def in_window(events: pd.DataFrame, days: int, as_of: pd.Timestamp) -> pd.DataFrame:
    start = as_of - pd.Timedelta(days=days)
    return events[(events["ts"] > start) & (events["ts"] <= as_of)]
