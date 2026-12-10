"""Timestamp parsing."""

import pandas as pd


def to_utc(events: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    out["ts"] = pd.to_datetime(out["ts"])
    return out
