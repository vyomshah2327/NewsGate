"""Round 3 universe selection: a written rule applied to facts about each candidate.

``select_universe`` takes the ranked candidate list and a table of facts (instrument type, price coverage,
number of timed articles, number of earnings announcements) and returns the tickers to use. It contains no
judgement: the same inputs always give the same answer, and a candidate that fails a rule is replaced by
the next one in rank order within its group.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

QUOTA = {"small": 34, "mid": 33, "large": 33}


@dataclass(frozen=True)
class UniverseRule:
    quote_type: str = "EQUITY"
    min_price_share: float = 0.95        # share of the benchmark's trading days with a price
    max_edge_gap_days: int = 5           # the series must start and end within this many days of the window
    min_timed_articles: int = 200
    min_earnings_share: float = 0.8      # share of the quarters expected in the window


def expected_quarters(start: pd.Timestamp, end: pd.Timestamp) -> int:
    return max(int((end - start).days / 91.3), 1)


def build_facts(
    candidates: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    news_counts: pd.Series,
    earnings_counts: pd.Series,
    instruments: pd.DataFrame,
    benchmark_dates: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """One row per candidate with the quantities the rule needs."""
    types = instruments.set_index("ticker")["quote_type"].to_dict() if len(instruments) else {}
    rows = []
    window = benchmark_dates[(benchmark_dates >= start) & (benchmark_dates <= end)]
    for ticker in candidates["ticker"]:
        px = prices.get(ticker)
        if px is None or px.empty:
            rows.append({"ticker": ticker, "quote_type": types.get(ticker, ""), "price_share": 0.0,
                         "first_gap_days": 9999, "last_gap_days": 9999,
                         "n_timed_articles": int(news_counts.get(ticker, 0)), "n_earnings": int(earnings_counts.get(ticker, 0))})
            continue
        dates = pd.DatetimeIndex(px["date"]).unique()
        covered = dates.intersection(window)
        rows.append({
            "ticker": ticker,
            "quote_type": types.get(ticker, ""),
            "price_share": len(covered) / max(len(window), 1),
            "first_gap_days": abs((dates.min() - window.min()).days) if len(window) else 9999,
            "last_gap_days": abs((window.max() - dates.max()).days) if len(window) else 9999,
            "n_timed_articles": int(news_counts.get(ticker, 0)),
            "n_earnings": int(earnings_counts.get(ticker, 0)),
        })
    return pd.DataFrame(rows)


def select_universe(candidates: pd.DataFrame, facts: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                    rule: UniverseRule = UniverseRule(), quota: dict[str, int] | None = None,
                    exclude: set[str] | None = None) -> pd.DataFrame:
    """Return the chosen tickers with ``size_group`` and the reason each rejected candidate failed."""
    quota = quota or QUOTA
    need_earn = rule.min_earnings_share * expected_quarters(start, end)
    merged = candidates.merge(facts, on="ticker", how="left")
    reasons = []
    for r in merged.itertuples():
        why = []
        if str(r.quote_type) != rule.quote_type:
            why.append(f"instrument type {r.quote_type or 'unknown'}")
        if not (r.price_share >= rule.min_price_share and r.first_gap_days <= rule.max_edge_gap_days
                and r.last_gap_days <= rule.max_edge_gap_days):
            why.append("incomplete price history")
        if r.n_timed_articles < rule.min_timed_articles:
            why.append("too few timed articles")
        if r.n_earnings < need_earn:
            why.append("too few earnings dates")
        if exclude and r.ticker in exclude:
            why.append("already used in another study")
        reasons.append("; ".join(why))
    merged["rejected_because"] = reasons
    merged["size_group"] = merged["size_tercile"]
    chosen = []
    for group, limit in quota.items():
        ok = merged[(merged["size_group"] == group) & (merged["rejected_because"] == "")].sort_values("rank_in_tercile")
        chosen.append(ok.head(limit))
    selected = pd.concat(chosen).sort_values("ticker").reset_index(drop=True)
    merged["selected"] = merged["ticker"].isin(selected["ticker"])
    selected.attrs["audit"] = merged
    return selected
