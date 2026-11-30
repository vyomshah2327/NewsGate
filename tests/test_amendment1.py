"""Amendment 1: overnight gap target, company-specific news filter, exclusion list, Alpaca provider."""

import importlib.util
from datetime import date

import numpy as np
import pandas as pd
import pytest

from newsgate.config import config_from_dict
from newsgate.data.sources import TimedNewsSource
from newsgate.data.universe import select_universe
from newsgate.labels import add_targets

spec = importlib.util.spec_from_file_location("fetch_round3_news", "scripts/fetch_round3_news.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def _prices(dates):
    n = len(dates)
    close = 100 + np.arange(n, dtype=float)
    return pd.DataFrame({"ticker": "AAA", "date": pd.to_datetime(dates), "open": close + 0.5, "close": close,
                         "adj_close": close, "high": close + 1, "low": close - 1, "volume": 1e6})


def test_gap_target_is_previous_close_to_open():
    prices = _prices(["2025-03-03", "2025-03-04", "2025-03-05"])
    out = add_targets(prices, None, 1, origin="open", kind="gap")
    row = out.loc[("AAA", pd.Timestamp("2025-03-04"))]
    assert row["tgt_fwd_ret"] == pytest.approx(np.log(101.5 / 100.0))
    assert np.isnan(out.iloc[0]["tgt_fwd_ret"])  # no previous session


def test_gap_target_is_missing_after_a_long_data_gap_but_not_a_long_weekend():
    prices = _prices(["2025-03-03", "2025-03-07", "2025-03-17", "2025-03-18"])
    out = add_targets(prices, None, 1, origin="open", kind="gap")["tgt_fwd_ret"]
    assert not np.isnan(out.loc[("AAA", pd.Timestamp("2025-03-07"))])  # 4 calendar days
    assert np.isnan(out.loc[("AAA", pd.Timestamp("2025-03-17"))])  # 10 calendar days
    assert not np.isnan(out.loc[("AAA", pd.Timestamp("2025-03-18"))])


def test_gap_target_needs_horizon_one_and_open_origin():
    prices = _prices(["2025-03-03", "2025-03-04", "2025-03-05"])
    with pytest.raises(ValueError):
        add_targets(prices, None, 5, origin="open", kind="gap")
    base = {"data": {"source": "synthetic"}, "target": {"kind": "gap", "horizon": 1, "origin": "close"}}
    with pytest.raises(Exception):
        config_from_dict(base)
    base["target"]["origin"] = "open"
    assert config_from_dict(base).target.kind == "gap"
    with pytest.raises(Exception):
        config_from_dict({"data": {"source": "synthetic"}, "target": {"kind": "other"}})


def _news_file(tmp_path, with_symbols=True):
    rows = [("AAA", "2025-03-04 12:00:00", "one company", 1), ("AAA", "2025-03-04 13:00:00", "round up", 9),
            ("AAA", "2025-03-04 14:00:00", "five", 5)]
    frame = pd.DataFrame(rows, columns=["ticker", "datetime", "headline", "n_symbols"])
    frame["timezone"] = "UTC"
    if not with_symbols:
        frame = frame.drop(columns="n_symbols")
    path = tmp_path / "news.csv"
    frame.to_csv(path, index=False)
    return path


def test_company_specific_filter_drops_roundups(tmp_path):
    out = TimedNewsSource(_news_file(tmp_path), ["AAA"], max_symbols=5).load()
    assert sorted(out["headline"]) == ["five", "one company"]
    assert len(TimedNewsSource(_news_file(tmp_path), ["AAA"]).load()) == 3


def test_filter_refuses_a_file_without_symbol_counts(tmp_path):
    with pytest.raises(Exception, match="n_symbols"):
        TimedNewsSource(_news_file(tmp_path, with_symbols=False), ["AAA"], max_symbols=5).load()


def test_universe_selection_honours_the_exclusion_list():
    start, end = pd.Timestamp("2022-01-03"), pd.Timestamp("2025-12-31")
    cands = pd.DataFrame({"ticker": ["AAA", "BBB"], "size_tercile": "small", "rank_in_tercile": [1, 2]})
    facts = pd.DataFrame({"ticker": ["AAA", "BBB"], "quote_type": "EQUITY", "price_share": 1.0, "first_gap_days": 0,
                          "last_gap_days": 0, "n_timed_articles": 500, "n_earnings": 20})
    out = select_universe(cands, facts, start, end, quota={"small": 1, "mid": 0, "large": 0}, exclude={"AAA"})
    assert out["ticker"].tolist() == ["BBB"]


def test_alpaca_sends_keys_follows_pages_and_counts_symbols():
    calls = []
    pages = [{"news": [{"created_at": "2025-03-04T13:00:00Z", "headline": "A", "source": "benzinga", "url": "u", "symbols": ["AAPL"]}],
              "next_page_token": "t1"},
             {"news": [{"created_at": "2025-03-04T14:00:00Z", "headline": "B", "source": "benzinga", "url": "v", "symbols": ["AAPL", "MSFT", "X"]},
                       {"created_at": "", "headline": "no time"}], "next_page_token": None}]

    def fake(url, headers=None):
        calls.append((url, headers))
        return pages[len(calls) - 1]

    p = fetch.Alpaca("KEY", fetch=fake, secret="SECRET")
    p.seconds_between_calls = 0
    rows = p.window("AAPL", date(2025, 3, 1), date(2025, 3, 31))
    assert [r["n_symbols"] for r in rows] == [1, 3] and rows[0]["datetime"] == "2025-03-04 13:00:00"
    assert calls[0][1] == {"APCA-API-KEY-ID": "KEY", "APCA-API-SECRET-KEY": "SECRET"}
    assert "page_token=t1" in calls[1][0] and "symbols=AAPL" in calls[0][0]
    assert "n_symbols" in fetch.COLUMNS


def test_market_adjusted_gap_subtracts_the_benchmark_gap():
    from newsgate.labels import market_overnight_gap

    stock = _prices(["2025-03-03", "2025-03-04", "2025-03-05"])
    spy = _prices(["2025-03-03", "2025-03-04", "2025-03-05"]).assign(ticker="SPY", open=lambda d: d["close"] + 2.0)
    mkt_gap = market_overnight_gap(pd.concat([stock, spy]), "SPY")
    assert mkt_gap.loc[pd.Timestamp("2025-03-04")] == pytest.approx(np.log(103.0 / 100.0))
    out = add_targets(stock, mkt_gap.reset_index(), 1, origin="open", kind="gap_excess")
    row = out.loc[("AAA", pd.Timestamp("2025-03-04"))]
    assert row["tgt_fwd_ret"] == pytest.approx(np.log(101.5 / 100.0) - np.log(103.0 / 100.0))
    with pytest.raises(ValueError):
        add_targets(stock, pd.DataFrame({"date": [], "mkt_logret": []}), 1, origin="open", kind="gap_excess")


def test_explicit_holdout_start_and_skipped_period():
    from newsgate.evaluation import PurgedExpandingWindowSplit

    dates = pd.bdate_range("2020-01-01", periods=600).to_numpy()
    plan = PurgedExpandingWindowSplit(200, 60, 5, 0.2, holdout_start="2021-09-01").partition(dates)
    assert plan.holdout_dates.min() >= np.datetime64("2021-09-01") and plan.holdout_dates.min() < np.datetime64("2021-09-04")
    assert plan.dev_dates.max() < plan.holdout_dates.min() - np.timedelta64(5, "D") + np.timedelta64(1, "D")
    with pytest.raises(Exception):
        config_from_dict({"data": {"source": "synthetic", "skip_from": "2026-01-01"}})
    cfg = config_from_dict({"data": {"source": "synthetic", "skip_from": "2026-01-01", "skip_to": "2026-04-28"},
                            "evaluation": {"holdout_start": "2026-05-01"}})
    assert cfg.evaluation.holdout_start == "2026-05-01"
