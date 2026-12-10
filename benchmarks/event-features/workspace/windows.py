"""Window selection."""

import pandas as pd


def in_window(events: pd.DataFrame, days: int, as_of: pd.Timestamp) -> pd.DataFrame:
    end = events["ts"].max()
    start = end - pd.Timedelta(days=days)
    return events[(events["ts"] >= start) & (events["ts"] <= end)]
