"""Download timestamped company news from a web API (run this on your own computer).

    export NEWS_API_KEY=your_key_here          # never paste a key into a file or a chat
    python scripts/fetch_round3_news.py --provider finnhub --start 2025-11-30 --end 2026-11-27
    python scripts/fetch_round3_news.py --provider alphavantage --start 2022-01-01 --end 2026-11-27

    # Alpaca (Benzinga news with exact times, free account, history from about 2016) needs two variables:
    export ALPACA_KEY=...  ALPACA_SECRET=...
    python scripts/fetch_round3_news.py --provider alpaca --start 2022-01-01 --end 2026-11-27
    python scripts/fetch_round3_news.py --provider polygon --start 2024-01-01 --end 2026-11-27

Providers (check each one's current plan limits and terms of use before relying on them):

* alpaca        free account; Benzinga news with exact times, history from about 2016. Recommended.
* finnhub       free key; the free plan only reaches back about one year.
* alphavantage  free key allows very few calls per day; a paid key is needed for a multi-year download.
* polygon       free key is rate limited to a few calls a minute; history depth depends on the plan.

Writes one CSV per ticker to data/raw/round3/news/by_ticker/ (a stopped run resumes where it left off), then
the combined file data/raw/round3/news/news_timed.csv with the columns ticker, datetime, timezone, headline,
source, url. All timestamps are UTC. No filtering by topic, relevance or sentiment is applied.

The downloaded news is licensed data for your own research use: do not commit it to the repository
(``data/`` is ignored by git) and do not share the files.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

COLUMNS = ["ticker", "datetime", "timezone", "headline", "source", "url", "n_symbols"]
Fetcher = Callable[[str], object]


def http_get_json(url: str, retries: int = 5, pause: float = 5.0, headers: dict | None = None):
    """GET a URL and parse JSON, waiting and retrying when the service says "too many requests"."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "newsgate-research", **(headers or {})}), timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(pause * (attempt + 1))
                continue
            raise
        except urllib.error.URLError:
            if attempt < retries - 1:
                time.sleep(pause)
                continue
            raise
    return None


def _utc(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Provider:
    name = ""
    page_cap = 10**9          # a response this long may have been cut off, so the window is split
    seconds_between_calls = 1.0

    def __init__(self, key: str, fetch: Fetcher = http_get_json, secret: str | None = None):
        self.key, self.fetch, self.secret = key, fetch, secret

    def window(self, ticker: str, start: date, end: date) -> list[dict]:
        raise NotImplementedError


class Finnhub(Provider):
    name = "finnhub"
    page_cap = 200
    seconds_between_calls = 1.1

    def window(self, ticker, start, end):
        q = urllib.parse.urlencode({"symbol": ticker, "from": start.isoformat(), "to": end.isoformat(), "token": self.key})
        data = self.fetch(f"https://finnhub.io/api/v1/company-news?{q}") or []
        out = []
        for item in data:
            if not item.get("datetime") or not item.get("headline"):
                continue
            ts = datetime.fromtimestamp(int(item["datetime"]), tz=timezone.utc)
            out.append({"ticker": ticker, "datetime": _utc(ts), "headline": item["headline"],
                        "source": item.get("source", ""), "url": item.get("url", "")})
        return out if len(data) < self.page_cap else out + [{"_truncated": True}]


class AlphaVantage(Provider):
    name = "alphavantage"
    page_cap = 1000
    seconds_between_calls = 0.9

    def window(self, ticker, start, end):
        q = urllib.parse.urlencode({
            "function": "NEWS_SENTIMENT", "tickers": ticker, "limit": 1000, "sort": "EARLIEST",
            "time_from": start.strftime("%Y%m%dT0000"), "time_to": (end + timedelta(days=1)).strftime("%Y%m%dT0000"),
            "apikey": self.key})
        data = self.fetch(f"https://www.alphavantage.co/query?{q}") or {}
        if "feed" not in data:
            raise RuntimeError(f"Alpha Vantage: {data.get('Note') or data.get('Information') or data}")
        out = []
        for item in data["feed"]:
            raw = item.get("time_published")
            if not raw or not item.get("title"):
                continue
            ts = datetime.strptime(raw, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)  # documented as UTC: verify on a sample
            out.append({"ticker": ticker, "datetime": _utc(ts), "headline": item["title"],
                        "source": item.get("source", ""), "url": item.get("url", "")})
        return out if len(data["feed"]) < self.page_cap else out + [{"_truncated": True}]


class Polygon(Provider):
    name = "polygon"
    seconds_between_calls = 12.5  # the free plan allows about five calls a minute

    def window(self, ticker, start, end):
        q = urllib.parse.urlencode({
            "ticker": ticker, "published_utc.gte": start.isoformat(), "published_utc.lte": f"{end.isoformat()}T23:59:59Z",
            "limit": 1000, "order": "asc", "sort": "published_utc", "apiKey": self.key})
        url = f"https://api.polygon.io/v2/reference/news?{q}"
        out = []
        while url:
            data = self.fetch(url) or {}
            for item in data.get("results", []):
                ts = datetime.fromisoformat(item["published_utc"].replace("Z", "+00:00"))
                out.append({"ticker": ticker, "datetime": _utc(ts), "headline": item.get("title", ""),
                            "source": (item.get("publisher") or {}).get("name", ""), "url": item.get("article_url", "")})
            nxt = data.get("next_url")
            url = f"{nxt}&apiKey={self.key}" if nxt else None
            if url:
                time.sleep(self.seconds_between_calls)
        return out


class Alpaca(Provider):
    """Benzinga news through the Alpaca market data API. Each article lists every ticker it is tagged with."""

    name = "alpaca"
    seconds_between_calls = 0.35  # the free plan allows 200 calls a minute; stay under it

    def window(self, ticker, start, end):
        base = {"symbols": ticker, "start": f"{start.isoformat()}T00:00:00Z", "end": f"{end.isoformat()}T23:59:59Z",
                "limit": 50, "sort": "asc", "include_content": "false"}
        headers = {"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.secret or ""}
        out, token = [], None
        while True:
            params = {**base, **({"page_token": token} if token else {})}
            data = self.fetch(f"https://data.alpaca.markets/v1beta1/news?{urllib.parse.urlencode(params)}", headers=headers) or {}
            for item in data.get("news") or []:
                if not item.get("created_at") or not item.get("headline"):
                    continue
                ts = datetime.fromisoformat(item["created_at"].replace("Z", "+00:00"))
                out.append({"ticker": ticker, "datetime": _utc(ts), "headline": item["headline"],
                            "source": item.get("source", ""), "url": item.get("url", ""),
                            "n_symbols": len(item.get("symbols") or [])})
            token = data.get("next_page_token")
            if not token:
                return out
            time.sleep(self.seconds_between_calls)


PROVIDERS = {"alpaca": Alpaca, "finnhub": Finnhub, "alphavantage": AlphaVantage, "polygon": Polygon}


def fetch_range(provider: Provider, ticker: str, start: date, end: date, sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    """Fetch a date range, splitting it in half whenever the response may have been cut off."""
    rows = provider.window(ticker, start, end)
    sleep(provider.seconds_between_calls)
    truncated = any(r.get("_truncated") for r in rows)
    rows = [r for r in rows if not r.get("_truncated")]
    if truncated and (end - start).days >= 1:
        mid = start + (end - start) // 2
        return fetch_range(provider, ticker, start, mid, sleep) + fetch_range(provider, ticker, mid + timedelta(days=1), end, sleep)
    return rows


def months(start: date, end: date):
    """Month-sized windows covering ``start`` to ``end``."""
    cur = start
    while cur <= end:
        nxt = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        yield cur, min(nxt - timedelta(days=1), end)
        cur = nxt


def fetch_ticker(provider: Provider, ticker: str, start: date, end: date, sleep: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    rows: list[dict] = []
    for a, b in months(start, end):
        rows += fetch_range(provider, ticker, a, b, sleep)
    frame = pd.DataFrame(rows, columns=["ticker", "datetime", "headline", "source", "url", "n_symbols"])
    frame = frame.drop_duplicates(["datetime", "headline"]).sort_values("datetime")
    frame.insert(2, "timezone", "UTC")
    return frame[COLUMNS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    ap.add_argument("--candidates", default="configs/round3_candidates.csv")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", default=str(date.today() - timedelta(days=1)))
    ap.add_argument("--out", default="data/raw/round3/news")
    ap.add_argument("--key-env", default="NEWS_API_KEY", help="name of the environment variable holding the key")
    ap.add_argument("--limit-tickers", type=int, default=None, help="trial run on the first N tickers")
    ap.add_argument("--force", action="store_true", help="download tickers again even if their file exists")
    args = ap.parse_args()

    if args.provider == "alpaca":
        key, secret = os.environ.get("ALPACA_KEY", "").strip(), os.environ.get("ALPACA_SECRET", "").strip()
        if not key or not secret:
            raise SystemExit("Set the environment variables ALPACA_KEY and ALPACA_SECRET first (see the top of this file).")
        provider = Alpaca(key, secret=secret)
    else:
        key = os.environ.get(args.key_env)
        if not key:
            raise SystemExit(f"Set the environment variable {args.key_env} to your API key first (see the top of this file).")
        provider = PROVIDERS[args.provider](key)
    out = Path(args.out)
    (out / "by_ticker").mkdir(parents=True, exist_ok=True)
    tickers = list(pd.read_csv(args.candidates)["ticker"])[: args.limit_tickers]
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    for i, ticker in enumerate(tickers, 1):
        path = out / "by_ticker" / f"{ticker}.csv"
        if path.exists() and not args.force:
            print(f"[{i}/{len(tickers)}] {ticker}: already downloaded")
            continue
        try:
            frame = fetch_ticker(provider, ticker, start, end)
        except Exception as exc:  # keep going; a failed ticker is simply replaced by the selection rule
            print(f"[{i}/{len(tickers)}] {ticker}: FAILED ({exc})")
            if "Information" in str(exc) or "Note" in str(exc):
                print("The service is refusing further calls (a daily limit?). Stopping; run again later to resume.")
                break
            continue
        frame.to_csv(path, index=False)
        print(f"[{i}/{len(tickers)}] {ticker}: {len(frame)} articles")
    parts = sorted((out / "by_ticker").glob("*.csv"))
    if parts:
        combined = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        combined.to_csv(out / "news_timed.csv", index=False)
        print(f"Wrote {out / 'news_timed.csv'}: {len(combined):,} articles, {combined['ticker'].nunique()} tickers, "
              f"{combined['datetime'].min()} to {combined['datetime'].max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
