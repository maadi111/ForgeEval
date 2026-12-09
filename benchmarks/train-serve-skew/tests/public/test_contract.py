"""Public tests: API contract only. Passing them is necessary, not sufficient."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "workspace"))
sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "data"))
from generate import make_customers
from service import ScoringService


def test_online_and_batch_return_probabilities():
    df, y = make_customers(400, seed=0)
    svc = ScoringService().fit(df, y)
    batch = svc.predict_batch(df.head(5))
    assert batch.shape == (5,) and np.all((batch >= 0) & (batch <= 1))
    rec = {"amount": 55.0, "tenure_months": 12.0, "num_orders": 4.0, "plan": "basic"}
    assert 0.0 <= svc.predict_one(rec) <= 1.0
