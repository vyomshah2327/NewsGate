"""Apply the pre-registered universe rule to the round 3 data and write the chosen tickers.

    python scripts/select_round3_universe.py --data-dir data/raw/round3 --candidates configs/round3_candidates.csv

Reads data/raw/round3/news/news_timed.csv, prices/, earnings.csv and instruments.csv. Writes
configs/round3_universe.csv (ticker, size_group, ...) and data/raw/round3/universe_audit.csv, which lists every
candidate and the reason it was rejected, so the selection can be checked line by line. Only counts and
coverage are used: no returns, no model output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from newsgate.data.sources import FnspidPriceSource, TimedNewsSource
from newsgate.data.universe import build_facts, select_universe


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/raw/round3")
    ap.add_argument("--candidates", default="configs/round3_candidates.csv")
    ap.add_argument("--news", default=None, help="timed news file (default: <data-dir>/news/news_timed.csv)")
    ap.add_argument("--timezone", default="UTC", help="zone of news timestamps that carry no offset or timezone column")
    ap.add_argument("--out", default="configs/round3_universe.csv")
    ap.add_argument("--exclude-file", default=None,
                    help="text or CSV file of tickers to skip because another study already used them (one per line, or a ticker column)")
    args = ap.parse_args()

    data = Path(args.data_dir)
    candidates = pd.read_csv(args.candidates)
    tickers = list(candidates["ticker"])
    news = TimedNewsSource(args.news or data / "news" / "news_timed.csv", tickers, source_tz=args.timezone).load()
    start, end = news["published_at"].min().normalize(), news["published_at"].max().normalize()
    print(f"News window: {start.date()} to {end.date()} ({len(news):,} articles)")

    price_source = FnspidPriceSource(data / "prices")
    prices = {}
    for t in tickers + ["SPY"]:
        try:
            prices[t] = price_source.load([t])
        except FileNotFoundError:
            pass
    if "SPY" not in prices:
        raise SystemExit("SPY prices are needed as the trading calendar; run scripts/fetch_round3_data.py first")
    earnings = pd.read_csv(data / "earnings.csv")
    when = pd.to_datetime(earnings["announced_at_utc"], errors="coerce")
    in_window = earnings[(when >= start) & (when <= end + pd.Timedelta(days=1))]
    instruments = pd.read_csv(data / "instruments.csv").fillna("")

    facts = build_facts(candidates, prices, news.groupby("ticker").size(), in_window.groupby("ticker").size(),
                        instruments, pd.DatetimeIndex(prices["SPY"]["date"]), start, end)
    exclude = None
    if args.exclude_file:
        raw = Path(args.exclude_file).read_text().replace(",", "\n").split()
        exclude = {t.strip().upper() for t in raw if t.strip() and t.strip().lower() != "ticker"}
        print(f"Skipping {len(exclude)} tickers listed in {args.exclude_file}")
    selected = select_universe(candidates, facts, start, end, exclude=exclude)
    audit = selected.attrs["audit"]
    audit.to_csv(data / "universe_audit.csv", index=False)
    selected[["ticker", "size_group", "rank_in_tercile", "market_cap", "n_news_days"]].to_csv(args.out, index=False)
    print(selected["size_group"].value_counts().to_string())
    print(f"Selected {len(selected)} tickers -> {args.out}; audit of all {len(audit)} candidates -> {data / 'universe_audit.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
