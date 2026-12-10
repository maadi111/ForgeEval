"""Public tests: clean web-only data, predictions made at the latest event. Necessary, not sufficient."""

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "workspace"))
from pipeline import build_features
from schema import FEATURE_COLUMNS


def _events():
    return pd.DataFrame({
        "event_id": ["a", "b", "c", "d"],
        "user_id": [1, 1, 2, 2],
        "ts": ["2026-01-01 10:00:00", "2026-01-09 12:00:00", "2026-01-05 08:00:00", "2026-01-09 18:00:00"],
        "amount": [10.0, 30.0, 5.0, 15.0],
        "status": ["ok", "ok", "ok", "refund"],
        "source": ["web"] * 4,
    })


def test_columns_and_index():
    out = build_features(_events(), "2026-01-09 18:00:00")
    assert list(out.columns) == FEATURE_COLUMNS
    assert list(out.index) == [1, 2]


def test_basic_values():
    out = build_features(_events(), "2026-01-09 18:00:00")
    assert out.loc[1, "n_orders_7d"] == 1
    assert out.loc[2, "n_orders_7d"] == 2
    assert out.loc[2, "refund_rate_30d"] == 0.5
    assert abs(out.loc[1, "avg_amount_30d"] - 20.0) < 1e-9
    assert abs(out.loc[2, "days_since_last"]) < 1e-9
