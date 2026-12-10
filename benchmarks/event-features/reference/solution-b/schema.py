"""Data contract for the event stream consumed by the feature pipeline.

Columns of an events frame:
  event_id  str   unique per real event; the ingestion layer may deliver the same event more than once
  user_id   int
  ts        str   ISO-8601 local time of the source system, WITHOUT a UTC offset
  amount    float order amount; ``MISSING_AMOUNT`` means the amount was not recorded (it is not a real value)
  status    str   "ok" or "refund"
  source    str   "web" or "app"

All feature windows are half-open on the left: an event is inside a window of ``d`` days ending at
``as_of`` when ``as_of - d < ts <= as_of`` (``ts`` in UTC).

Output: one row per user with at least one event at or before ``as_of`` (users whose events all come later are
absent), indexed by ``user_id``, with the columns of ``FEATURE_COLUMNS``. ``n_orders_7d`` counts every distinct event
in the 7-day window, whatever its status or amount. ``refund_rate_30d`` is the share of distinct events in the 30-day
window with status "refund". ``avg_amount_30d`` is the mean of the recorded amounts in the 30-day window.
``days_since_last`` is the time from the user's latest event to ``as_of``, in days. A user with nothing in a window
gets 0 for the count, and 0.0 for a rate or an average that would otherwise be undefined.
"""

MISSING_AMOUNT = -1.0
FEATURE_COLUMNS = ["n_orders_7d", "refund_rate_30d", "avg_amount_30d", "days_since_last"]
