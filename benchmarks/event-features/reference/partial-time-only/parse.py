"""Timestamp parsing."""

import pandas as pd
from config import SOURCE_UTC_OFFSET_HOURS


def to_utc(events: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    offset = out["source"].map(SOURCE_UTC_OFFSET_HOURS).astype(float)
    out["ts"] = pd.to_datetime(out["ts"]) - pd.to_timedelta(offset, unit="h")
    return out
