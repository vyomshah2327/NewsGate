"""Earnings calendar: which trading day reacts to each scheduled announcement.

The file has one row per announcement with ``ticker`` and ``announced_at_utc`` (naive UTC), and
optionally a ``session`` column (bmo, amc, dmh or unknown). The reaction day is the first trading day
whose session contains the market's reaction:

* before the open (bmo) or during market hours (dmh): the same trading day;
* after the close (amc): the next trading day;
* unknown time of day (a date only): both the same day and the next trading day, because either
  could be the reaction day.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from newsgate.data.calendar import TradingCalendar
from newsgate.data.schemas import check_columns

MARKET_TZ = "America/New_York"
CLOSE_MINUTES = 16 * 60

_TIME_ALIASES = ("announced_at_utc", "announced_at", "datetime", "date")


def load_earnings(path: str | Path) -> pd.DataFrame:
    """Read an earnings file and return ``ticker``, ``announced_at`` (naive UTC) and ``session``."""
    path = Path(path)
    raw = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    time_col = next((c for c in _TIME_ALIASES if c in raw.columns), None)
    if time_col is None:
        raise ValueError(f"Earnings file {path} needs one of these columns: {list(_TIME_ALIASES)}")
    check_columns(raw, ["ticker"], f"earnings file {path}")
    when = pd.to_datetime(raw[time_col], errors="coerce", utc=True).dt.tz_localize(None)
    out = pd.DataFrame({"ticker": raw["ticker"].astype(str), "announced_at": when})
    out["session"] = raw["session"].astype(str).str.lower() if "session" in raw.columns else "auto"
    return out.dropna(subset=["announced_at"]).reset_index(drop=True)


def reaction_days(earnings: pd.DataFrame, calendar: TradingCalendar) -> pd.DataFrame:
    """Return ``ticker`` and ``reaction_date`` rows (one per announcement, two when the time is unknown)."""
    if earnings.empty:
        return pd.DataFrame({"ticker": pd.Series(dtype=str), "reaction_date": pd.Series(dtype="datetime64[ns]")})
    utc = pd.to_datetime(earnings["announced_at"]).dt.tz_localize("UTC")
    local = utc.dt.tz_convert(MARKET_TZ).dt.tz_localize(None)
    session = earnings["session"].astype(str).to_numpy()
    # A value at exactly 00:00 UTC with no session is a date without a time, not 19:00 or 20:00 the evening before.
    utc_midnight = (utc.dt.hour == 0) & (utc.dt.minute == 0)
    date_only = utc_midnight.to_numpy() & np.isin(session, ["auto", "unknown"])
    local_date = pd.Series(np.where(date_only, utc.dt.tz_localize(None).dt.normalize(), local.dt.normalize()), index=local.index)
    local_date = pd.to_datetime(local_date)
    minutes = (local.dt.hour * 60 + local.dt.minute).to_numpy()

    midnight = minutes == 0
    unknown = (session == "unknown") | ((session == "auto") & (midnight | date_only)) | date_only
    after_close = np.where(session == "amc", True, np.where(np.isin(session, ["bmo", "dmh"]), False, minutes >= CLOSE_MINUTES))

    same_or_next = calendar.next_trading_day(local_date, strict=False)   # the date itself if it is a trading day
    strictly_next = calendar.next_trading_day(local_date, strict=True)
    first = pd.DatetimeIndex(np.where(after_close & ~unknown, strictly_next, same_or_next))
    rows = [pd.DataFrame({"ticker": earnings["ticker"].to_numpy(), "reaction_date": first})]
    if unknown.any():
        rows.append(pd.DataFrame({"ticker": earnings["ticker"].to_numpy()[unknown], "reaction_date": strictly_next[unknown]}))
    out = pd.concat(rows, ignore_index=True).dropna(subset=["reaction_date"])
    return out.drop_duplicates().sort_values(["ticker", "reaction_date"]).reset_index(drop=True)
