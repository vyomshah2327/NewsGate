"""Download daily prices and earnings dates for the round 3 candidate list (run this on your own computer).

Needs the optional dependency ``yfinance`` (``pip install yfinance``) and internet access.

    python scripts/fetch_round3_data.py --candidates configs/round3_candidates.csv \
        --start 2021-10-01 --out data/raw/round3

Writes, under ``--out``:
    prices/<TICKER>.csv   Date, Open, High, Low, Close, Adj Close, Volume   (also SPY)
    earnings.csv          ticker, announced_at_utc, session   (session: bmo, amc, dmh or unknown)
    instruments.csv       ticker, quote_type, name            (used to exclude funds)
    fetch_log.csv         one line per ticker with what was found and any error
    MANIFEST.txt          the download date, library version and a checksum of every file

Nothing here looks at returns or news. It only downloads and records what the data source returned.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BMO_BEFORE_MINUTES = 9 * 60 + 30   # before the 09:30 ET open
AMC_AFTER_MINUTES = 16 * 60        # at or after the 16:00 ET close


def classify_session(ts_et: pd.Timestamp) -> str:
    """bmo (before the open), amc (after the close), dmh (during market hours) or unknown (date only)."""
    if ts_et.hour == 0 and ts_et.minute == 0:
        return "unknown"
    minutes = ts_et.hour * 60 + ts_et.minute
    if minutes < BMO_BEFORE_MINUTES:
        return "bmo"
    if minutes >= AMC_AFTER_MINUTES:
        return "amc"
    return "dmh"


def fetch_one(yf, ticker: str, start: str, out: Path) -> dict:
    info = {"ticker": ticker, "n_price_rows": 0, "n_earnings": 0, "quote_type": "", "name": "", "error": ""}
    try:
        t = yf.Ticker(ticker)
        hist = t.history(start=start, auto_adjust=False, actions=False)
        if len(hist):
            hist = hist.reset_index()
            hist["Date"] = pd.to_datetime(hist["Date"]).dt.tz_localize(None).dt.normalize()
            cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
            hist[cols].to_csv(out / "prices" / f"{ticker}.csv", index=False)
            info["n_price_rows"] = len(hist)
        try:
            meta = t.get_info()
            info["quote_type"] = str(meta.get("quoteType", ""))
            info["name"] = str(meta.get("shortName", ""))
        except Exception as exc:  # metadata is optional; the selection rule will treat it as unknown
            info["error"] += f"info: {exc}; "
        try:
            earn = t.get_earnings_dates(limit=60)
            if earn is not None and len(earn):
                idx = pd.DatetimeIndex(earn.index)
                et = idx.tz_convert("America/New_York") if idx.tz is not None else idx.tz_localize("America/New_York")
                rows = pd.DataFrame({
                    "ticker": ticker,
                    "announced_at_utc": et.tz_convert("UTC").tz_localize(None),
                    "session": [classify_session(x) for x in et],
                })
                rows = rows[rows["announced_at_utc"] >= pd.Timestamp(start)]
                rows.to_csv(out / f"_earn_{ticker}.csv", index=False)
                info["n_earnings"] = len(rows)
        except Exception as exc:
            info["error"] += f"earnings: {exc}; "
    except Exception as exc:
        info["error"] += f"history: {exc}"
    return info


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", default="configs/round3_candidates.csv")
    ap.add_argument("--tickers-file", default=None, help="plain text file of tickers (one per line); used instead of --candidates")
    ap.add_argument("--start", default="2021-10-01", help="earliest price date (a few months before the news window)")
    ap.add_argument("--out", default="data/raw/round3")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between tickers")
    args = ap.parse_args()

    import yfinance as yf

    out = Path(args.out)
    (out / "prices").mkdir(parents=True, exist_ok=True)
    if args.tickers_file:
        tickers = [t.strip().upper() for t in Path(args.tickers_file).read_text().split() if t.strip()]
    else:
        tickers = list(pd.read_csv(args.candidates)["ticker"])
    tickers = tickers + ["SPY"]
    log = []
    for i, ticker in enumerate(tickers, 1):
        row = fetch_one(yf, ticker, args.start, out)
        log.append(row)
        print(f"[{i}/{len(tickers)}] {ticker}: {row['n_price_rows']} price rows, {row['n_earnings']} earnings, {row['error'] or 'ok'}")
        time.sleep(args.pause)

    pd.DataFrame(log).to_csv(out / "fetch_log.csv", index=False)
    pd.DataFrame(log)[["ticker", "quote_type", "name"]].to_csv(out / "instruments.csv", index=False)
    parts = sorted(out.glob("_earn_*.csv"))
    earnings = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True) if parts else pd.DataFrame(
        columns=["ticker", "announced_at_utc", "session"])
    earnings.sort_values(["ticker", "announced_at_utc"]).to_csv(out / "earnings.csv", index=False)
    for p in parts:
        p.unlink()

    files = sorted(f for f in out.rglob("*") if f.is_file() and f.name != "MANIFEST.txt")
    with open(out / "MANIFEST.txt", "w") as fh:
        fh.write(f"downloaded_at_utc: {datetime.now(timezone.utc).isoformat()}\n")
        fh.write(f"yfinance: {getattr(yf, '__version__', 'unknown')}\n")
        for f in files:
            fh.write(f"{sha256(f)}  {f.relative_to(out)}\n")
    print(f"Done. {len(tickers)} tickers; see {out / 'fetch_log.csv'} for problems.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
