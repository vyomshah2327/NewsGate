"""The news download script, tested with fake API responses (no network)."""

import importlib.util
from datetime import date, datetime, timezone

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("fetch_round3_news", "scripts/fetch_round3_news.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)

NO_SLEEP = lambda s: None  # noqa: E731


def _unix(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def test_months_cover_the_range_exactly():
    parts = list(fetch.months(date(2024, 1, 15), date(2024, 3, 10)))
    assert parts == [(date(2024, 1, 15), date(2024, 1, 31)), (date(2024, 2, 1), date(2024, 2, 29)), (date(2024, 3, 1), date(2024, 3, 10))]


def test_finnhub_rows_are_normalised_to_utc_text():
    data = [{"datetime": _unix("2025-12-01T13:30:00"), "headline": "Apple news", "source": "Reuters", "url": "u1"},
            {"datetime": 0, "headline": "no time"}, {"datetime": 5, "headline": ""}]
    p = fetch.Finnhub("k", fetch=lambda url: data)
    rows = p.window("AAPL", date(2025, 12, 1), date(2025, 12, 31))
    assert rows == [{"ticker": "AAPL", "datetime": "2025-12-01 13:30:00", "headline": "Apple news", "source": "Reuters", "url": "u1"}]


def test_a_full_page_triggers_splitting_until_the_pieces_fit():
    accepted = []  # windows whose response was short enough to be complete

    def fake(url):
        q = dict(pair.split("=") for pair in url.split("?")[1].split("&"))
        a, b = date.fromisoformat(q["from"]), date.fromisoformat(q["to"])
        days = (b - a).days + 1
        n = 200 if days > 8 else days  # a window of more than 8 days overflows the cap of 200
        if n < 200:
            accepted.append((a, b))
        return [{"datetime": _unix(f"{a.isoformat()}T12:00:00") + i, "headline": f"h {a} {i}"} for i in range(n)]

    p = fetch.Finnhub("k", fetch=fake)
    rows = fetch.fetch_range(p, "AAPL", date(2025, 12, 1), date(2025, 12, 31), NO_SLEEP)
    assert all(not r.get("_truncated") for r in rows)
    assert all((b - a).days + 1 <= 8 for a, b in accepted)
    covered = sorted(d for a, b in accepted for d in pd.date_range(a, b))
    assert covered == list(pd.date_range("2025-12-01", "2025-12-31"))  # no gaps and no overlaps
    assert len(rows) == sum((b - a).days + 1 for a, b in accepted)


def test_alphavantage_parses_times_and_reports_a_refusal():
    good = {"feed": [{"title": "T", "time_published": "20250102T143000", "source": "S", "url": "u"}]}
    rows = fetch.AlphaVantage("k", fetch=lambda url: good).window("MSFT", date(2025, 1, 1), date(2025, 1, 31))
    assert rows[0]["datetime"] == "2025-01-02 14:30:00" and rows[0]["headline"] == "T"
    with pytest.raises(RuntimeError, match="rate limit"):
        fetch.AlphaVantage("k", fetch=lambda url: {"Information": "rate limit reached"}).window("MSFT", date(2025, 1, 1), date(2025, 1, 31))


def test_polygon_follows_pagination():
    pages = {
        "first": {"results": [{"published_utc": "2025-03-01T14:00:00Z", "title": "a", "publisher": {"name": "P"}, "article_url": "x"}],
                  "next_url": "https://api.polygon.io/next?cursor=1"},
        "second": {"results": [{"published_utc": "2025-03-02T15:00:00Z", "title": "b", "publisher": {}, "article_url": "y"}]},
    }
    seen = []

    def fake(url):
        seen.append(url)
        return pages["second"] if "cursor=1" in url else pages["first"]

    p = fetch.Polygon("k", fetch=fake)
    p.seconds_between_calls = 0
    rows = p.window("AAPL", date(2025, 3, 1), date(2025, 3, 31))
    assert [r["headline"] for r in rows] == ["a", "b"] and len(seen) == 2 and "apiKey=k" in seen[1]
    assert rows[0]["datetime"] == "2025-03-01 14:00:00"


def test_fetch_ticker_drops_duplicates_and_writes_the_standard_columns():
    p = fetch.Finnhub("k", fetch=lambda url: [{"datetime": _unix("2025-12-02T10:00:00"), "headline": "same", "source": "s", "url": "u"}])
    frame = fetch.fetch_ticker(p, "AAPL", date(2025, 12, 1), date(2026, 1, 31), NO_SLEEP)  # two months return the same row
    assert list(frame.columns) == fetch.COLUMNS and len(frame) == 1 and (frame["timezone"] == "UTC").all()


def test_downloaded_file_is_readable_by_the_pipeline_loader(tmp_path):
    from newsgate.data.sources import TimedNewsSource

    p = fetch.Finnhub("k", fetch=lambda url: [{"datetime": _unix("2025-12-02T10:00:00"), "headline": "hello", "source": "s", "url": "u"}])
    fetch.fetch_ticker(p, "AAPL", date(2025, 12, 1), date(2025, 12, 31), NO_SLEEP).to_csv(tmp_path / "news.csv", index=False)
    out = TimedNewsSource(tmp_path / "news.csv").load()
    assert out["ticker"].tolist() == ["AAPL"] and out["published_at"].iloc[0] == pd.Timestamp("2025-12-02 10:00") and out["has_time"].all()
