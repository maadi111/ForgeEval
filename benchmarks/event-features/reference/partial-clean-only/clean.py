"""Cleaning steps applied before feature computation."""

import pandas as pd
from schema import MISSING_AMOUNT


def clean(events: pd.DataFrame) -> pd.DataFrame:
    out = events.drop_duplicates(subset="event_id", keep="first").copy()
    out["amount_known"] = out["amount"].where(out["amount"] != MISSING_AMOUNT)
    return out.reset_index(drop=True)
