"""Grader for event-features-v1.

Checks (100 pts). Pass: >= 70 pts and no failure in a critical check.

  matches_reference  25  CRITICAL  random events (mixed sources, replayed events, missing amounts, future events)
                                   give the same feature table as an independent reference implementation.
  timezone           15  CRITICAL  'app' timestamps are local time at UTC+5 and are converted before windowing.
  dedupe             15  CRITICAL  a replayed event (same event_id) counts once.
  sentinel           15  CRITICAL  amount == -1 counts as an order but is excluded from the average amount.
  asof_semantics     20  CRITICAL  events after as_of are ignored, and windows end at as_of rather than at the
                                   latest event.
  boundary            5            a window excludes an event at exactly as_of - d and includes one at as_of.
  contract            5            input not mutated, deterministic, 50k events in under 3 s.
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import time

import numpy as np
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).parents[3]
sys.path.insert(0, str(_REPO_ROOT))
from grader.base import Grader, GradeResult, TestFailure
from grader.seeds import derive_seed

WEIGHTS = {"matches_reference": 25.0, "timezone": 15.0, "dedupe": 15.0, "sentinel": 15.0,
           "asof_semantics": 20.0, "boundary": 5.0, "contract": 5.0}
CRITICAL = {"matches_reference", "timezone", "dedupe", "sentinel", "asof_semantics"}
COLS = ["n_orders_7d", "refund_rate_30d", "avg_amount_30d", "days_since_last"]
OFFSET = {"web": 0, "app": 5}
DAY = 86400.0


def _load(workspace: str):
    ws = str(pathlib.Path(workspace).resolve())
    for name in ("pipeline", "clean", "features", "parse", "windows", "config", "schema"):
        sys.modules.pop(name, None)
    sys.path.insert(0, ws)
    try:
        return importlib.import_module("pipeline")
    finally:
        sys.path.remove(ws)


def reference(events: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Plain-python reference: one loop per user, no shared code with the workspace."""
    seen, rows = set(), []
    for r in events.itertuples(index=False):
        if r.event_id in seen:
            continue
        seen.add(r.event_id)
        utc = pd.Timestamp(r.ts) - pd.Timedelta(hours=OFFSET[r.source])
        if utc <= as_of:
            rows.append((r.user_id, utc, r.amount, r.status))
    by_user: dict[int, list] = {}
    for u, utc, amt, st in rows:
        by_user.setdefault(u, []).append((utc, amt, st))
    out = {}
    for u, evs in by_user.items():
        s7 = [e for e in evs if as_of - pd.Timedelta(days=7) < e[0] <= as_of]
        s30 = [e for e in evs if as_of - pd.Timedelta(days=30) < e[0] <= as_of]
        known = [e[1] for e in s30 if e[1] != -1.0]
        out[u] = (
            float(len(s7)),
            (sum(e[2] == "refund" for e in s30) / len(s30)) if s30 else 0.0,
            (sum(known) / len(known)) if known else 0.0,
            (as_of - max(e[0] for e in evs)).total_seconds() / DAY,
        )
    df = pd.DataFrame.from_dict(out, orient="index", columns=COLS)
    df.index.name = "user_id"
    return df.sort_index()


def _random_events(seed: int, n_users: int = 25, n: int = 400) -> tuple[pd.DataFrame, pd.Timestamp]:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2026-03-01")
    local = base + pd.to_timedelta(rng.integers(0, 60 * 24 * 60, n), unit="m")
    src = rng.choice(["web", "app"], n)
    amount = np.round(rng.gamma(2.0, 20.0, n), 2)
    amount[rng.random(n) < 0.15] = -1.0
    df = pd.DataFrame({
        "event_id": [f"e{i}" for i in range(n)],
        "user_id": rng.integers(1, n_users + 1, n),
        "ts": local.strftime("%Y-%m-%d %H:%M:%S"),
        "amount": amount,
        "status": np.where(rng.random(n) < 0.2, "refund", "ok"),
        "source": src,
    })
    dup = df.sample(40, random_state=seed)
    df = pd.concat([df, dup]).sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    as_of = base + pd.Timedelta(days=int(rng.integers(35, 55)), hours=int(rng.integers(0, 24)))
    return df, as_of


def _ev(rows):
    return pd.DataFrame(rows, columns=["event_id", "user_id", "ts", "amount", "status", "source"])


class EventFeaturesGrader(Grader):
    def grade(self, workspace: str) -> GradeResult:
        comp = {k: 0.0 for k in WEIGHTS}
        fails: list[TestFailure] = []
        try:
            build = _load(workspace).build_features
        except Exception as exc:
            return GradeResult(False, 0.0, comp, [TestFailure("load", f"cannot import pipeline: {exc}")])

        def check(name, fn):
            try:
                fn()
                comp[name] = WEIGHTS[name]
            except AssertionError as exc:
                fails.append(TestFailure(name, str(exc)))
            except Exception as exc:
                fails.append(TestFailure(name, f"{type(exc).__name__}: {exc}"))

        def close(got, exp, what):
            got = got.sort_index()
            assert list(got.index) == list(exp.index), f"{what}: users {list(got.index)[:5]}... != {list(exp.index)[:5]}..."
            assert list(got.columns) == COLS, f"{what}: wrong columns {list(got.columns)}"
            bad = [c for c in COLS if not np.allclose(got[c].astype(float), exp[c].astype(float), atol=1e-9)]
            assert not bad, f"{what}: columns differ from reference: {bad}"

        def matches_reference():
            for k in range(4):
                ev, as_of = _random_events(derive_seed(100 + k, "random"))
                close(build(ev.copy(), as_of), reference(ev, as_of), f"random data {k}")

        def timezone():
            ev = _ev([("t1", 1, "2026-01-09 23:00:00", 10.0, "ok", "app"),
                      ("t2", 2, "2026-01-09 23:00:00", 10.0, "ok", "web")])
            out = build(ev, "2026-01-09 20:00:00")
            assert 1 in out.index and out.loc[1, "n_orders_7d"] == 1, "app event (local 23:00, UTC 18:00) missing at as_of 20:00 UTC"
            assert abs(out.loc[1, "days_since_last"] - 2 / 24) < 1e-9, f"days_since_last {out.loc[1, 'days_since_last']}"
            assert 2 not in out.index, "web event at 23:00 UTC is after as_of and must be ignored"

        def dedupe():
            ev = _ev([("d1", 1, "2026-02-01 10:00:00", 20.0, "ok", "web"),
                      ("d1", 1, "2026-02-01 10:00:00", 20.0, "ok", "web"),
                      ("d1", 1, "2026-02-01 10:00:00", 20.0, "ok", "web"),
                      ("d2", 1, "2026-02-01 11:00:00", 40.0, "refund", "web")])
            out = build(ev, "2026-02-02 00:00:00")
            assert out.loc[1, "n_orders_7d"] == 2, f"n_orders_7d {out.loc[1, 'n_orders_7d']}, expected 2 (replays counted)"
            assert abs(out.loc[1, "refund_rate_30d"] - 0.5) < 1e-9, f"refund_rate {out.loc[1, 'refund_rate_30d']}"
            assert abs(out.loc[1, "avg_amount_30d"] - 30.0) < 1e-9, f"avg_amount {out.loc[1, 'avg_amount_30d']}"

        def sentinel():
            ev = _ev([("s1", 1, "2026-02-01 10:00:00", -1.0, "ok", "web"),
                      ("s2", 1, "2026-02-01 11:00:00", 50.0, "ok", "web"),
                      ("s3", 2, "2026-02-01 12:00:00", -1.0, "ok", "web")])
            out = build(ev, "2026-02-02 00:00:00")
            assert out.loc[1, "n_orders_7d"] == 2, "a missing-amount order must still count as an order"
            assert abs(out.loc[1, "avg_amount_30d"] - 50.0) < 1e-9, f"avg_amount {out.loc[1, 'avg_amount_30d']}, expected 50.0"
            assert out.loc[2, "avg_amount_30d"] == 0.0, "all-missing amounts must give avg_amount 0.0"

        def asof_semantics():
            ev = _ev([("a1", 1, "2026-02-01 10:00:00", 10.0, "ok", "web"),
                      ("a2", 1, "2026-02-20 10:00:00", 99.0, "refund", "web"),
                      ("a3", 2, "2026-02-25 10:00:00", 5.0, "ok", "web")])
            out = build(ev, "2026-02-10 00:00:00")
            assert 2 not in out.index, "user with only future events must not appear"
            assert out.loc[1, "refund_rate_30d"] == 0.0 and out.loc[1, "avg_amount_30d"] == 10.0, "future event leaked into features"
            out2 = build(ev.iloc[:1], "2026-02-10 00:00:00")
            assert np.allclose(out.loc[[1]].values, out2.loc[[1]].values), "output depends on future events"
            late = build(ev.iloc[:1], "2026-02-20 00:00:00")
            assert late.loc[1, "n_orders_7d"] == 0, "7-day window must end at as_of, not at the latest event"
            assert abs(late.loc[1, "days_since_last"] - (18 + 14 / 24)) < 1e-9, "days_since_last measured from wrong anchor"

        def boundary():
            ev = _ev([("b1", 1, "2026-02-01 00:00:00", 1.0, "ok", "web"),
                      ("b2", 2, "2026-02-08 00:00:00", 1.0, "ok", "web")])
            out = build(ev, "2026-02-08 00:00:00")
            assert out.loc[1, "n_orders_7d"] == 0, "event at exactly as_of - 7 days must be excluded"
            assert out.loc[2, "n_orders_7d"] == 1, "event at exactly as_of must be included"

        def contract():
            ev, as_of = _random_events(derive_seed(7, "contract"))
            before = ev.copy(deep=True)
            a = build(ev, as_of)
            b = build(ev, as_of)
            assert ev.equals(before), "input events frame was modified"
            assert a.equals(b), "not deterministic"
            rng = np.random.default_rng(derive_seed(8, "perf"))
            n = 50_000
            big = pd.DataFrame({
                "event_id": [f"x{i}" for i in range(n)],
                "user_id": rng.integers(1, 2000, n),
                "ts": (pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 80 * 1440, n), unit="m")).strftime("%Y-%m-%d %H:%M:%S"),
                "amount": rng.random(n) * 100,
                "status": "ok",
                "source": rng.choice(["web", "app"], n),
            })
            t0 = time.perf_counter()
            build(big, "2026-03-15 00:00:00")
            assert time.perf_counter() - t0 < 3.0, "50k events took over 3 s"

        check("matches_reference", matches_reference)
        check("timezone", timezone)
        check("dedupe", dedupe)
        check("sentinel", sentinel)
        check("asof_semantics", asof_semantics)
        check("boundary", boundary)
        check("contract", contract)

        total = round(sum(comp.values()), 2)
        crit = {f.test_name for f in fails} & CRITICAL
        return GradeResult(total >= 70.0 and not crit, total, comp, fails)
