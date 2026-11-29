"""Scheduled-event features (prefix ``cal``): what the earnings calendar says about the target window.

Earnings dates are published weeks in advance, so they are known when the prediction is made. They are
not news, which is why they belong in the *baseline*: a model with calendar features cannot be credited
for news merely revealing that an announcement is due.

For each row the "first session" is the first session of the target window: day ``t`` when predicting
before the open, and the next session when predicting at the close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from newsgate.features.base import FeatureBlock, FeatureContext

DAYS_TO_NEXT_CAP = 30
DAYS_SINCE_LAST_CAP = 63


class EarningsCalendarFeatures(FeatureBlock):
    prefix = "cal"

    def _compute(self, ctx: FeatureContext) -> pd.DataFrame:
        if ctx.earnings is None:
            raise ValueError("calendar features need an earnings calendar")
        by_ticker = {t: g["reaction_date"].to_numpy(dtype="datetime64[ns]") for t, g in ctx.earnings.groupby("ticker")}
        step = 0 if ctx.origin == "open" else 1
        pieces = []
        for ticker, g in ctx.prices.sort_values(["ticker", "date"]).groupby("ticker", sort=True):
            dates = g["date"].to_numpy(dtype="datetime64[ns]")
            n = len(dates)
            # session position of every reaction day (the first session on or after it)
            react = by_ticker.get(ticker, np.array([], dtype="datetime64[ns]"))
            react = react[react >= dates[0]]  # announcements before the first price row are not on this calendar
            pos = np.unique(np.searchsorted(dates, react, side="left")) if len(react) else np.array([], dtype=int)
            pos = pos[pos < n]
            first = np.arange(n) + step
            is_reaction = np.zeros(n + 2, dtype=bool)
            is_reaction[pos] = True
            today = is_reaction[np.minimum(first, n + 1)]
            in_window = np.zeros(n, dtype=bool)
            for k in range(ctx.horizon):
                in_window |= is_reaction[np.minimum(first + k, n + 1)]
            if len(pos):
                nxt = np.searchsorted(pos, first, side="left")  # first reaction session at or after ``first``
                to_next = np.where(nxt < len(pos), pos[np.minimum(nxt, len(pos) - 1)] - first, DAYS_TO_NEXT_CAP)
                prev = nxt - 1  # last reaction session strictly before ``first``
                since = np.where(prev >= 0, first - pos[np.maximum(prev, 0)], DAYS_SINCE_LAST_CAP)
            else:
                to_next = np.full(n, DAYS_TO_NEXT_CAP)
                since = np.full(n, DAYS_SINCE_LAST_CAP)
            pieces.append(pd.DataFrame({
                "ticker": ticker,
                "date": g["date"].to_numpy(),
                "cal_reaction_today": today.astype("float64"),
                "cal_reaction_in_window": in_window.astype("float64"),
                "cal_days_to_next": np.clip(to_next, 0, DAYS_TO_NEXT_CAP).astype("float64"),
                "cal_days_since_last": np.clip(since, 0, DAYS_SINCE_LAST_CAP).astype("float64"),
            }))
        return pd.concat(pieces, ignore_index=True).set_index(["ticker", "date"])
