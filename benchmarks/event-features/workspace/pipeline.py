"""Entry point: build the feature table for a prediction made at ``as_of`` (a UTC timestamp)."""

import pandas as pd
from clean import clean
from features import compute
from parse import to_utc


def build_features(events: pd.DataFrame, as_of) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of)
    df = to_utc(events)
    df = clean(df)
    return compute(df, as_of)
