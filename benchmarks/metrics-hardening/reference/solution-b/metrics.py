"""Binary classification metrics for a model-monitoring service.

``y_true`` holds 0/1 labels; ``y_score`` holds predicted probabilities in [0, 1].
``evaluate`` returns a dict with the keys ``auc``, ``accuracy``, ``precision``, ``recall``,
``f1``, ``ece`` and ``n``. A sample is predicted positive when its score is at or above
``threshold``. ``ece`` is the expected calibration error over ``N_BINS`` equal-width bins on [0, 1].
Invalid input raises ``ValueError``: mismatched lengths, empty input, non-finite or out-of-range scores,
labels other than 0/1, or only one class present. The caller's arrays are never modified.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

N_BINS = 10


def _check(y_true, y_score):
    t = np.array(y_true, dtype=float).ravel()
    s = np.array(y_score, dtype=float).ravel()
    problems = [
        len(t) != len(s),
        len(t) == 0,
        not np.isfinite(s).all(),
        not np.isfinite(t).all(),
    ]
    if any(problems):
        raise ValueError("invalid input: length mismatch, empty or non-finite values")
    if (s < 0).any() or (s > 1).any():
        raise ValueError("scores must lie in [0, 1]")
    if not set(np.unique(t)) <= {0.0, 1.0}:
        raise ValueError("labels must be 0 or 1")
    if len(set(t)) < 2:
        raise ValueError("need both classes")
    return t.astype(int), s


def _safe_div(a, b):
    return a / b if b else 0.0


def evaluate(y_true, y_score, threshold=0.5):
    t, s = _check(y_true, y_score)
    pred = s >= threshold
    tp = int(np.sum(pred & (t == 1)))
    precision = _safe_div(tp, int(pred.sum()))
    recall = _safe_div(tp, int((t == 1).sum()))
    f1 = _safe_div(2 * precision * recall, precision + recall)
    bins = np.clip(np.floor(s * N_BINS).astype(int), 0, N_BINS - 1)
    ece = sum(
        float(np.mean(bins == b)) * abs(t[bins == b].mean() - s[bins == b].mean())
        for b in range(N_BINS)
        if np.any(bins == b)
    )
    return {
        "auc": float(roc_auc_score(t, s)),
        "accuracy": float(np.mean(pred == t)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "ece": float(ece),
        "n": int(len(t)),
    }
