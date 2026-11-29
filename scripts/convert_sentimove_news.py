"""Convert the shared Benzinga news files (one parquet per ticker) into the Round 3 news format.

    python scripts/convert_sentimove_news.py --news-dir data/sentimove_data/data/news \
        --out data/raw/round3/news/news_timed.csv --tickers-out configs/round3_tickers.txt

Input columns used: created_at (UTC), headline, source, url, symbols (the list of tickers tagged on the article).
Output columns: ticker, datetime, timezone, headline, source, url, n_symbols. The ticker is the file's own ticker;
n_symbols is the number of tickers tagged on the article, so that round-ups can be dropped later.
Rows before ``--first-date`` are dropped (a handful of stray 2012 to 2015 rows). The news is licensed: the output
stays under data/ and out of git.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def convert(news_dir: Path, first_date: str) -> pd.DataFrame:
    frames = []
    for path in sorted(news_dir.glob("*.parquet")):
        ticker = path.stem.upper()
        raw = pd.read_parquet(path, columns=["id", "created_at", "headline", "source", "url", "symbols"])
        out = pd.DataFrame({
            "ticker": ticker,
            "id": raw["id"].to_numpy(),
            "datetime": pd.to_datetime(raw["created_at"], utc=True),
            "headline": raw["headline"].astype(str).str.strip(),
            "source": raw["source"].astype(str),
            "url": raw["url"].astype(str),
            "n_symbols": raw["symbols"].map(lambda s: 0 if s is None else len(s)).to_numpy(),
        })
        frames.append(out)
    if not frames:
        raise SystemExit(f"No parquet files in {news_dir}")
    news = pd.concat(frames, ignore_index=True)
    news = news[news["headline"].str.len() > 0]
    news = news[news["datetime"] >= pd.Timestamp(first_date, tz="UTC")]
    news = news.drop_duplicates(["ticker", "id"])
    news["datetime"] = news["datetime"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d %H:%M:%S")
    news["timezone"] = "UTC"
    cols = ["ticker", "datetime", "timezone", "headline", "source", "url", "n_symbols"]
    return news.sort_values(["ticker", "datetime"])[cols].reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--news-dir", required=True)
    ap.add_argument("--out", default="data/raw/round3/news/news_timed.csv")
    ap.add_argument("--tickers-out", default="configs/round3_tickers.txt")
    ap.add_argument("--first-date", default="2016-01-01")
    args = ap.parse_args()
    news = convert(Path(args.news_dir), args.first_date)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    news.to_csv(out, index=False)
    tickers = sorted(news["ticker"].unique())
    Path(args.tickers_out).write_text("\n".join(tickers) + "\n")
    print(f"Wrote {out}: {len(news)} articles, {len(tickers)} tickers, {news['datetime'].min()} to {news['datetime'].max()}")
    print(f"Wrote {args.tickers_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
