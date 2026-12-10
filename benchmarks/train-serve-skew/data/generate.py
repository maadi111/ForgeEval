"""Synthetic customer-churn style data with a skewed numeric, missing values and a category."""

import numpy as np
import pandas as pd

PLANS = ["basic", "plus", "pro"]


def make_customers(n: int, seed: int, missing_rate: float = 0.08):
    rng = np.random.default_rng(seed)
    amount = np.round(np.exp(rng.normal(4.0, 1.1, size=n)), 2)  # heavy right tail
    tenure = np.round(rng.uniform(1, 72, size=n), 1)
    orders = rng.poisson(6, size=n).astype(float)
    plan = rng.choice(PLANS, size=n, p=[0.5, 0.3, 0.2])
    z = (
        1.1 * (np.log1p(amount) - 4.0)
        - 0.03 * (tenure - 36)
        + 0.12 * (orders - 6)
        + np.where(plan == "pro", -0.8, np.where(plan == "plus", 0.2, 0.5))
    )
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(int)
    df = pd.DataFrame({"amount": amount, "tenure_months": tenure, "num_orders": orders, "plan": plan})
    for col in ["amount", "tenure_months", "num_orders"]:
        df.loc[rng.uniform(size=n) < missing_rate, col] = np.nan
    return df, y
